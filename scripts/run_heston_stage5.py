"""Stage 5 pilot: validation-selected Heston grids and recurrent regularization."""
from __future__ import annotations
import csv, json, time, warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch, yaml
from deephedge.benchmarks.heston_delta_grid import build_grid, model_delta_heston
from deephedge.evaluate import evaluate_strategy
from deephedge.models.features import make_features_heston
from deephedge.models.strategy import DeepHedge
from deephedge.payoffs import european_call
from deephedge.portfolio import terminal_pnl
from deephedge.pricing.heston_exact import heston_call_price
from deephedge.pricing.heston_greeks import heston_greeks
from deephedge.simulators.heston import simulate_heston
from deephedge.train import position_turnover_penalties, train
from deephedge.utils.seeding import make_rng


def _jd(x):
    if isinstance(x,(np.floating,np.integer)): return x.item()
    if isinstance(x,np.ndarray): return x.tolist()
    raise TypeError(type(x).__name__)


def _simulate(cfg,split):
    h=cfg["heston"]
    return simulate_heston(cfg[f"n_{split}_paths"],cfg["n_steps"],cfg["T"],cfg["s0"],h["v0"],h["alpha"],h["b"],h["rho"],h["sigma"],
        make_rng(cfg["split_seeds"][split],split),integral_rule=cfg["integral_rule"],n_substeps=cfg["n_substeps"])


def _validation_states(pool,cfg,seed):
    """Validation-only states stratified by maturity, variance and ATM proximity."""
    rng=np.random.default_rng(seed);n=cfg["n_steps"];T=cfg["T"];K=cfg["strike"];rows=[]
    for k in range(n):
        s=pool["S"][:,k,0];v=pool["V"][:,k];x=np.log(s/K);q=np.quantile(v,[.2,.6])
        atm=np.flatnonzero(np.abs(x)<=max(.04,2*np.sqrt(cfg["heston"]["b"]*(T-k*T/n))))
        groups=((np.flatnonzero(v<=q[0]),atm,5),(np.flatnonzero(v<=q[0]),np.arange(len(v)),3),
                (np.flatnonzero((v>q[0])&(v<=q[1])),atm,3),(np.flatnonzero(v>q[1]),atm,2))
        for vi,xi,num in groups:
            ids=np.intersect1d(vi,xi)
            if ids.size: rows.extend((k,int(i)) for i in rng.choice(ids,min(num,len(ids)),replace=False))
    return sorted(set(rows))


def _error_stats(error,reference,threshold):
    e=np.abs(error);m=np.abs(reference)>threshold;r=e[m]/np.abs(reference[m])
    return {"mean_abs":float(e.mean()),"median_abs":float(np.median(e)),"p95_abs":float(np.quantile(e,.95)),
      "max_abs":float(e.max()),"relative_threshold":threshold,"n_relative":int(m.sum()),
      "relative_median":float(np.median(r)) if r.size else None,"relative_p95":float(np.quantile(r,.95)) if r.size else None,
      "relative_max":float(r.max()) if r.size else None}


def _grid_errors(grid,pool,records,reference,cfg):
    n=cfg["n_steps"];K=cfg["strike"];k=np.array([x[0] for x in records]);ids=np.array([x[1] for x in records])
    tau=cfg["T"]-k*cfg["T"]/n;s=pool["S"][ids,k,0];v=pool["V"][ids,k];x=np.log(s/K)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",RuntimeWarning);pred=grid.evaluate(tau,s,v,out_of_grid="warn")
    ok=np.isfinite(pred).all(axis=1);moneyness=np.abs(x)
    groups={"short_tau_le_5d":tau<=5/365,"tau_5_to_15d":(tau>5/365)&(tau<=15/365),"long_tau_gt_15d":tau>15/365,
      "variance_q1":v<=np.quantile(v,.25),"variance_q1_to_q3":(v>np.quantile(v,.25))&(v<=np.quantile(v,.75)),"variance_q4":v>np.quantile(v,.75),
      "atm_abs_x_le_0p01":moneyness<=.01,"near_atm_0p01_to_0p05":(moneyness>.01)&(moneyness<=.05),"outer_abs_x_gt_0p05":moneyness>.05}
    report={"n_states":len(k),"in_grid":int(ok.sum()),"out_of_grid":grid.last_out_of_grid_count,"warnings":[str(w.message) for w in caught],"greeks":{}}
    for j,name,threshold in ((0,"stock_delta",.05),(1,"variance_swap_delta",1.)):
        row=_error_stats(pred[ok,j]-reference[ok,j],reference[ok,j],threshold);row["strata"]={}
        for label,mask in groups.items():
            mask=mask&ok
            if mask.any():row["strata"][label]=_error_stats(pred[mask,j]-reference[mask,j],reference[mask,j],threshold)
        report["greeks"][name]=row
    scale=np.maximum(np.median(np.abs(reference[ok]),axis=0),1e-8)
    score=float(np.mean([report["greeks"][key]["median_abs"]/scale[j] for j,key in enumerate(("stock_delta","variance_swap_delta"))]))
    return report,score


def _pnl(S,delta,z,q):
    pnl=terminal_pnl(torch.as_tensor(S,dtype=torch.float64),torch.as_tensor(delta,dtype=torch.float64),torch.as_tensor(z,dtype=torch.float64),q,0.)
    return evaluate_strategy(S,delta,z,q,0.,.95,.1),pnl.detach().cpu().numpy()


def _holdings(S,delta,scale=(1.,25.)):
    d=np.asarray(delta);previous=np.concatenate((np.zeros_like(d[:,:1]),d[:,:-1]),axis=1);trade=d-previous;rows=[]
    for j,name in enumerate(("stock","variance_swap")[:d.shape[-1]]):
        a=np.abs(d[:,:,j]);t=np.abs(trade[:,:,j]);notional=t*np.abs(S[:,:d.shape[1],j])
        rows.append({"instrument":name,"holding_abs_p50":float(np.quantile(a,.5)),"holding_abs_p95":float(np.quantile(a,.95)),
          "holding_abs_p99":float(np.quantile(a,.99)),"holding_abs_max":float(a.max()),
          "change_abs_p95":float(np.quantile(t,.95)),"change_abs_max":float(t.max()),
          "unit_turnover_mean_per_path":float(t.sum(1).mean()),"dollar_turnover_proxy_mean_per_path":float(notional.sum(1).mean()),
          "normalized_position_energy":float(np.mean((d[:,:,j]/scale[j])**2)),"normalized_turnover_energy":float(np.mean((trade[:,:,j]/scale[j])**2))})
    return rows


def _recurrent_probe(model,features,delta):
    """Change previous swap holding while fixing validation state and stock holding."""
    row=int(np.argmax(np.abs(delta[:,0,1])));k=1;fk=features[row:row+1,k].detach();stock=float(delta[row,0,0]);actual=float(delta[row,0,1])
    prior_values=sorted(set([actual,0.,actual-100.,actual-50.,actual-25.,actual+25.,actual+50.,actual+100.]))
    perturb=[]
    for v in prior_values:
        prev=torch.tensor([[stock,v]],dtype=fk.dtype)
        with torch.no_grad():out=model.forward_step(k,fk,prev).cpu().numpy()[0]
        perturb.append({"previous_swap_holding":v,"current_stock_holding":float(out[0]),"current_swap_holding":float(out[1])})
    prev=torch.tensor([[stock,actual]],dtype=fk.dtype,requires_grad=True);out=model.forward_step(k,fk,prev)
    derivative=float(torch.autograd.grad(out[0,1],prev)[0][0,1])
    state_perturb=[]
    for dim,label,offsets in ((0,"log_moneyness",(-.1,-.05,.05,.1)),(1,"scaled_variance",(-2.,-1.,1.,2.))):
        for off in offsets:
            ff=fk.clone();ff[0,dim]+=off
            with torch.no_grad():o=model.forward_step(k,ff,prev.detach()).cpu().numpy()[0]
            state_perturb.append({"feature":label,"offset":off,"current_swap_holding":float(o[1])})
    return {"validation_path":row,"date_index":k,"features":fk.cpu().numpy()[0].tolist(),
      "fixed_previous_stock_holding":stock,"actual_previous_swap_holding":actual,
      "local_d_current_swap_d_previous_swap":derivative,"prior_holding_perturbations":perturb,"state_feature_perturbations":state_perturb}


def main():
    cfg=yaml.safe_load(Path("configs/heston_nocost_pilot.yaml").read_text(encoding="utf-8"));root=Path("results/heston_stage5");root.mkdir(parents=True,exist_ok=True)
    (root/"base_config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")
    torch.set_num_threads(int(cfg["torch_num_threads"]));started=time.perf_counter()
    pools={sp:_simulate(cfg,sp) for sp in ("train","val","test")};h=cfg["heston"];n=cfg["n_steps"];T=cfg["T"];K=cfg["strike"]
    q=heston_call_price(cfg["s0"],K,T,h["v0"],h["alpha"],h["b"],h["rho"],h["sigma"])
    xtr=np.log(pools["train"]["S"][:,:n,0]/K);vtr=pools["train"]["V"][:,:n]
    xr=(float(xtr.min()),float(xtr.max()));vr=(float(vtr.min()),float(vtr.max()));params={**h,"T":T,"K":K,"s0":cfg["s0"]}

    # Greek reference states are sampled exclusively from validation paths.
    recs=_validation_states(pools["val"],cfg,cfg["seed"]+84013);ki=np.array([x[0] for x in recs]);pi=np.array([x[1] for x in recs])
    tau=T-ki*T/n;s=pools["val"]["S"][pi,ki,0];v=pools["val"]["V"][pi,ki]
    ds,dv=heston_greeks(tau,s,v,K,h["alpha"],h["b"],h["rho"],h["sigma"]);ref=np.column_stack((ds,dv/(-np.expm1(-h["alpha"]*tau)/h["alpha"])))
    grids={};greek_reports={};grid_scores={}
    for name,spacing in (("piecewise","piecewise"),("atm_adaptive","atm_adaptive"),("atm_balanced","atm_balanced")):
        g=build_grid(params,n,x_range=xr,v_range=vr,n_x=41,n_v=25,spacing=spacing,transforms=("raw","asinh"),cache_dir="checkpoints/heston_delta_grid")
        report,gscore=_grid_errors(g,pools["val"],recs,ref,cfg);grids[name]=g;greek_reports[name]=report;grid_scores[name]={"scaled_median_greek_error":gscore}

    # Paired direct-vs-grid P&L on identical validation paths, after training-only
    # grid domains are frozen. This metric participates in grid selection.
    rng=np.random.default_rng(cfg["seed"]+32107);av=pools["val"]["V"][:,:n].mean(1);low=np.argsort(av)[:20]
    other=np.setdiff1d(np.arange(len(av)),low);path_ids=np.r_[low,rng.choice(other,40,replace=False)]
    Sv=pools["val"]["S"][path_ids];Vv=pools["val"]["V"][path_ids,:n]
    taus=np.broadcast_to(T-np.arange(n)*T/n,Vv.shape);spots=Sv[:,:n,0]
    ds,dv=heston_greeks(taus,spots,Vv,K,h["alpha"],h["b"],h["rho"],h["sigma"]);direct=np.stack((ds,dv/(-np.expm1(-h["alpha"]*taus)/h["alpha"])),axis=-1)
    zv=european_call(Sv[:,-1,0],K);direct_m,direct_pnl=_pnl(Sv,direct,zv,q);direct_std=max(float(direct_pnl.std(ddof=1)),1e-8);paired={}
    for name,g in grids.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always",RuntimeWarning);approx=g.evaluate(taus,spots,Vv,out_of_grid="direct")
        met,pnl=_pnl(Sv,approx,zv,q);delta_contrib=(direct-approx)*(Sv[:,1:,:]-Sv[:,:-1,:]);diff=direct_pnl-pnl
        paired[name]={"n_validation_paths":len(path_ids),"direct_pnl_std":direct_std,"candidate_pnl_std":float(pnl.std(ddof=1)),
          "out_of_grid_direct_fallback_states":g.last_out_of_grid_count,"warnings":[str(w.message) for w in caught],
          "mean_direct_minus_candidate_pnl":float(diff.mean()),"pnl_difference_rms":float(np.sqrt(np.mean(diff**2))),
          "pnl_difference_p95_abs":float(np.quantile(np.abs(diff),.95)),"pnl_difference_max_abs":float(np.max(np.abs(diff))),
          "stock_contribution_mean":float(delta_contrib[:,:,0].sum(1).mean()),"stock_contribution_rms":float(np.sqrt(np.mean(delta_contrib[:,:,0].sum(1)**2))),
          "variance_swap_contribution_mean":float(delta_contrib[:,:,1].sum(1).mean()),"variance_swap_contribution_rms":float(np.sqrt(np.mean(delta_contrib[:,:,1].sum(1)**2))),
          "direct_hedge_metrics":direct_m,"candidate_hedge_metrics":met}
        grid_scores[name]["normalized_pnl_rms"]=paired[name]["pnl_difference_rms"]/direct_std
        grid_scores[name]["combined_validation_score"]=.4*grid_scores[name]["scaled_median_greek_error"]+.6*grid_scores[name]["normalized_pnl_rms"]
    selected_grid_name=min(grid_scores,key=lambda k:grid_scores[k]["combined_validation_score"]);selected_grid=grids[selected_grid_name]
    grid_data={"training_only_bounds":{"log_moneyness":xr,"variance":vr},"n_moneyness_nodes":41,"validation_greek_states":len(recs),
      "validation_pnl_paths":path_ids.tolist(),"selection_rule":"0.4 * mean normalized median absolute Greek error + 0.6 * paired P&L difference RMS / direct-hedge P&L standard deviation",
      "selected":selected_grid_name,"scores":grid_scores,"greek_errors":greek_reports,"paired_pnl":paired}
    (root/"grid_validation.json").write_text(json.dumps(grid_data,indent=2,default=_jd),encoding="utf-8")

    features={sp:make_features_heston(torch.as_tensor(p["S"],dtype=torch.float32),torch.as_tensor(p["V"],dtype=torch.float32),cfg["s0"],h["b"]) for sp,p in pools.items()}
    z={sp:european_call(p["S"][:,-1,0],K) for sp,p in pools.items()};regscale=[1.,25.]
    candidates={"raw25_baseline":(None,0.,0.),"normalized25_baseline":([1.,25.],0.,0.),
      "normalized25_position_005":([1.,25.],.05,0.),"normalized25_position_020":([1.,25.],.20,0.),
      "normalized25_turnover_005":([1.,25.],0.,.05),"normalized25_turnover_020":([1.,25.],0.,.20),
      "normalized25_both_005":([1.,25.],.05,.05)}
    models={};metrics={};histories={}
    for name,(recscale,lp,lt) in candidates.items():
        torch.manual_seed(int(cfg["seed"]));m=DeepHedge(n,2,2,recurrent=True,output_scale=(1.,25.),normalization="layernorm",recurrent_scale=recscale)
        rn=f"heston_stage5_{name}";rc={**cfg,"run_name":rn,"risk":"mse","p0":q,"cost_eps":0.,"normalization":"layernorm",
           "recurrent_scale":recscale,"position_reg":lp,"turnover_reg":lt,"regularization_scale":regscale,
           "results_dir":str(root/"training_runs"),"checkpoints_dir":str(root/"checkpoints")}
        (root/f"{name}_config.yaml").write_text(yaml.safe_dump(rc,sort_keys=False),encoding="utf-8")
        best,_,hist=train(m,pools["train"]["S"],features["train"],z["train"],pools["val"]["S"],features["val"],z["val"],rc)
        models[name]=best;histories[name]=hist
        with torch.no_grad():dtr=best(features["train"]).cpu().numpy();dva=best(features["val"]).cpu().numpy()
        mt,_=_pnl(pools["train"]["S"],dtr,z["train"],q);mv,_=_pnl(pools["val"]["S"],dva,z["val"],q)
        pv=position_turnover_penalties(torch.as_tensor(pools["val"]["S"],dtype=torch.float32),torch.as_tensor(dva,dtype=torch.float32),regscale)
        metrics[name]={"train_mse":mt["mean_squared_hedging_error"],"validation_mse":mv["mean_squared_hedging_error"],
          "validation_std_pnl":mv["std_pnl"],"validation_cvar_0.95":mv["empirical_cvar_0.95"],
          "train_holding_turnover":_holdings(pools["train"]["S"],dtr,regscale),"validation_holding_turnover":_holdings(pools["val"]["S"],dva,regscale),
          "validation_position_energy":float(pv["position"]),"validation_turnover_energy":float(pv["turnover"]),
          "best_iteration":int(hist["eval_iteration"][int(np.argmin(hist["val_objective"]))]),"best_validation_training_objective":hist["best_val_objective"],
          "gradient_norm_p95":float(np.quantile(hist["grad_norm"],.95)),"gradient_norm_max":float(max(hist["grad_norm"])),
          "gradients_finite":bool(np.isfinite(hist["grad_norm"]).all())}
    baseline_val=metrics["normalized25_baseline"]["validation_mse"];limit=baseline_val*1.02
    eligible=[name for name,m in metrics.items() if name.startswith("normalized25_") and m["validation_mse"]<=limit]
    selected_model=min(eligible,key=lambda name:metrics[name]["validation_position_energy"]+metrics[name]["validation_turnover_energy"]) if eligible else "normalized25_baseline"

    # Measure recurrent and feature sensitivity on validation data only.
    recurrence={}
    for name in dict.fromkeys(("raw25_baseline","normalized25_baseline",selected_model)):
        with torch.no_grad():dva=models[name](features["val"]).cpu().numpy()
        recurrence[name]=_recurrent_probe(models[name],features["val"],dva)

    # Freeze selections before opening the held-out test results.
    test_results={};test_deltas={};test=pools["test"]
    for name in dict.fromkeys(("raw25_baseline","normalized25_baseline",selected_model)):
        d=models[name](features["test"]).detach().cpu().numpy();test_deltas[name]=d
        mt,_=_pnl(test["S"],d,z["test"],q)
        test_results[name]={"metrics":mt,"holdings_turnover":_holdings(test["S"],d,regscale)}
    dgrid=model_delta_heston(test["S"],test["V"],params,grid=selected_grid,out_of_grid="direct")
    grid_test,_=_pnl(test["S"],dgrid,z["test"],q)
    test_results["selected_heston_delta_grid"]={"metrics":grid_test,"direct_fallback_states":selected_grid.last_out_of_grid_count}
    dpost=test_deltas["raw25_baseline"].copy();dpost[:,:,1]=0.
    post_metrics,_=_pnl(test["S"],dpost,z["test"],q)
    test_results["raw25_posthoc_stock_only"]={"metrics":post_metrics,"note":"post-hoc zeroed swap holdings; not retrained"}

    selection_rule=(f"Among normalized candidates with validation MSE <= 1.02 * normalized25_baseline ({limit:.8g}), "
                    "choose the smallest sum of validation normalized position and turnover energies.")
    output={"config":cfg,"split_seeds":cfg["split_seeds"],"price":q,"grid_selected_by_validation":selected_grid_name,
      "model_selected_by_validation":selected_model,"model_selection_rule":selection_rule,
      "grid_validation":grid_data,"candidate_train_validation":metrics,"recurrent_validation_diagnostics":recurrence,
      "test_results_after_selection":test_results,"runtime_seconds":time.perf_counter()-started}
    (root/"metrics.json").write_text(json.dumps(output,indent=2,default=_jd),encoding="utf-8")
    (root/"training_histories.json").write_text(json.dumps(histories,indent=2,default=_jd),encoding="utf-8")
    with (root/"training_steps.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.writer(f);wr.writerow(["candidate","iteration","combined_objective","mse_objective","position_energy","turnover_energy"])
        for name,history in histories.items():
            for i,val in enumerate(history["train_loss"]):wr.writerow([name,i+1,val,history["train_base_objective"][i],history["train_position_penalty"][i],history["train_turnover_penalty"][i]])
    fig,ax=plt.subplots(figsize=(9,4))
    for name,history in histories.items():ax.plot(history["eval_iteration"],history["val_objective"],label=name)
    ax.set_xlabel("iteration");ax.set_ylabel("validation objective (MSE + configured terms)");ax.legend(fontsize=6);fig.tight_layout();fig.savefig(root/"validation_objectives.png",dpi=150);plt.close(fig)
    brief={"selected_grid":selected_grid_name,"grid_scores":grid_scores,"selected_model":selected_model,"regularization_selection_rule":selection_rule,
      "grid_paired_validation_pnl":{k:{x:v[x] for x in ("pnl_difference_rms","pnl_difference_p95_abs","pnl_difference_max_abs","stock_contribution_rms","variance_swap_contribution_rms")} for k,v in paired.items()},
      "candidate_validation":{k:{x:v[x] for x in ("train_mse","validation_mse","validation_std_pnl","validation_cvar_0.95","validation_position_energy","validation_turnover_energy","best_iteration")} for k,v in metrics.items()},
      "test_results":{k:v.get("metrics") for k,v in test_results.items()},"runtime_seconds":output["runtime_seconds"],"artifacts":str(root)}
    print(json.dumps(brief,indent=2,default=_jd))


if __name__=="__main__":main()
