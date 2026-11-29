"""Controlled 2k/1k/2k Heston pilot: adaptive grid and hedge candidates.

All model/grid choices use train and validation streams only. Test outcomes are
computed only after validation has selected the grid and model candidates.
The test split is shared by every reported strategy; no transaction costs.
"""
from __future__ import annotations

import copy
import csv
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from deephedge.benchmarks.heston_delta_grid import build_grid, model_delta_heston
from deephedge.evaluate import evaluate_strategy, summarize_holdings
from deephedge.models.features import make_features_heston
from deephedge.models.strategy import DeepHedge
from deephedge.payoffs import european_call
from deephedge.portfolio import terminal_pnl
from deephedge.pricing.heston_exact import heston_call_price
from deephedge.pricing.heston_greeks import heston_greeks
from deephedge.simulators.heston import simulate_heston
from deephedge.train import train
from deephedge.utils.seeding import make_rng


def _json_default(x):
    if isinstance(x, (np.floating, np.integer)): return x.item()
    if isinstance(x, np.ndarray): return x.tolist()
    raise TypeError(type(x).__name__)


def _make_pool(cfg):
    h=cfg["heston"]
    return simulate_heston(cfg["n_train_paths"],cfg["n_steps"],cfg["T"],cfg["s0"],h["v0"],
        h["alpha"],h["b"],h["rho"],h["sigma"],make_rng(cfg["split_seeds"]["train"],"train"),
        integral_rule=cfg["integral_rule"],n_substeps=cfg["n_substeps"])


def _simulate(cfg, split):
    h=cfg["heston"]
    return simulate_heston(cfg[f"n_{split}_paths"],cfg["n_steps"],cfg["T"],cfg["s0"],h["v0"],
        h["alpha"],h["b"],h["rho"],h["sigma"],make_rng(cfg["split_seeds"][split],split),
        integral_rule=cfg["integral_rule"],n_substeps=cfg["n_substeps"])


def _validation_states(pool,cfg,seed):
    """Independent validation-only sample, emphasizing short tau/low variance/ATM."""
    rng=np.random.default_rng(seed);n=cfg["n_steps"];T=cfg["T"];K=cfg["strike"]
    records=[]
    for k in range(n):
        tau=T-k*T/n;S=pool["S"][:,k,0];V=pool["V"][:,k];x=np.log(S/K)
        low=np.flatnonzero(V<=np.quantile(V,.20));mid=np.flatnonzero((V>np.quantile(V,.20))&(V<=np.quantile(V,.60)))
        high=np.flatnonzero(V>np.quantile(V,.60))
        atm=np.flatnonzero(np.abs(x)<=max(.04,2*np.sqrt(cfg["heston"]["b"]*tau)))
        groups=[(low,atm,5),(low,np.arange(len(V)),3),(mid,atm,3),(high,atm,2)]
        for varids,xids,count in groups:
            ids=np.intersect1d(varids,xids,assume_unique=False)
            if len(ids):
                pick=rng.choice(ids,size=min(count,len(ids)),replace=False)
                records.extend((k,int(i)) for i in pick)
    # Unique (date,path) pairs; deterministic ordering is useful for audits.
    return sorted(set(records))


def _grid_error(grid,pool,records,cfg,reference=None):
    h=cfg["heston"];K=cfg["strike"];n=cfg["n_steps"]
    ks=np.array([x[0] for x in records]);ids=np.array([x[1] for x in records]);tau=cfg["T"]-ks*cfg["T"]/n
    s=pool["S"][ids,ks,0];v=pool["V"][ids,ks]
    if reference is None:
        ds,dv=heston_greeks(tau,s,v,K,h["alpha"],h["b"],h["rho"],h["sigma"])
        den=-np.expm1(-h["alpha"]*tau)/h["alpha"]
        ref=np.column_stack((ds,dv/den))
    else:
        ref=reference
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",RuntimeWarning)
        approx=grid.evaluate(tau,s,v,out_of_grid="warn")
    valid=np.isfinite(approx).all(axis=1)
    x=np.log(s/K);out={"states":len(ks),"in_grid_states":int(valid.sum()),"out_of_grid":grid.last_out_of_grid_count,
        "out_of_grid_warnings":[str(w.message) for w in caught],"by_greek":{}}
    for j,name,threshold in ((0,"stock_delta",.05),(1,"variance_swap_delta",1.)):
        e=np.abs(approx[valid,j]-ref[valid,j]);rv=ref[valid,j];relative= e[np.abs(rv)>threshold]/np.abs(rv[np.abs(rv)>threshold])
        strata={"short_tau_le_5d":tau<=5/365,"tau_5_to_15d":(tau>5/365)&(tau<=15/365),"long_tau_gt_15d":tau>15/365,
                "variance_q1":v<=np.quantile(v,.25),"near_atm_abs_x_le_0p01":np.abs(x)<=.01,
                "atm_0p01_to_0p05":(np.abs(x)>.01)&(np.abs(x)<=.05),"away_atm_abs_x_gt_0p05":np.abs(x)>.05}
        row={"mean_abs":float(e.mean()),"median_abs":float(np.median(e)),"p95_abs":float(np.quantile(e,.95)),"max_abs":float(e.max()),
             "relative_threshold":threshold,"n_relative":int(len(relative)),"median_relative":float(np.median(relative)) if len(relative) else None,
             "p95_relative":float(np.quantile(relative,.95)) if len(relative) else None,"max_relative":float(relative.max()) if len(relative) else None,"strata":{}}
        for label,mask in strata.items():
            mask=mask & valid
            if mask.any(): row["strata"][label]={"n":int(mask.sum()),"mean_abs":float(e[mask].mean()),"p95_abs":float(np.quantile(e[mask],.95)),"max_abs":float(e[mask].max())}
        out["by_greek"][name]=row
    return out,approx,(ks,ids,tau,s,v,ref)


def _pnl_error(grid, test, cfg, price, path_ids):
    h=cfg["heston"];n=cfg["n_steps"];K=cfg["strike"]
    S=test["S"][path_ids];V=test["V"][path_ids,:n]
    tau=np.broadcast_to(cfg["T"]-np.arange(n)*cfg["T"]/n,V.shape);spot=S[:,:n,0]
    interp=grid.evaluate(tau,spot,V,out_of_grid="direct")
    ds,dv=heston_greeks(tau,spot,V,K,h["alpha"],h["b"],h["rho"],h["sigma"])
    direct=np.stack((ds,dv/(-np.expm1(-h["alpha"]*tau)/h["alpha"])),axis=-1)
    z=european_call(S[:,-1,0],K)
    pi=terminal_pnl(torch.as_tensor(S),torch.as_tensor(interp),torch.as_tensor(z),price,0.).numpy()
    pd=terminal_pnl(torch.as_tensor(S),torch.as_tensor(direct),torch.as_tensor(z),price,0.).numpy()
    contributions=(direct-interp)*(S[:,1:,:]-S[:,:-1,:])
    return {"paths":len(path_ids),"out_of_grid_states_direct_fallback":grid.last_out_of_grid_count,
      "pnl_direct_minus_interpolated_mean":float(np.mean(pd-pi)),"pnl_difference_rms":float(np.sqrt(np.mean((pd-pi)**2)),),
      "pnl_difference_p95_abs":float(np.quantile(np.abs(pd-pi),.95)),"pnl_difference_max_abs":float(np.max(np.abs(pd-pi))),
      "stock_delta_pnl_correction_rms":float(np.sqrt(np.mean(contributions[:,:,0].sum(1)**2))),
      "variance_delta_pnl_correction_rms":float(np.sqrt(np.mean(contributions[:,:,1].sum(1)**2))),
      "direct_pnl_std":float(pd.std(ddof=1)),"interpolated_pnl_std":float(pi.std(ddof=1))}


def _holding_table(delta):
    rows=[]
    for j,name in enumerate(("stock","variance_swap")[:delta.shape[-1]]):
        for k in range(delta.shape[1]):
            x=delta[:,k,j];a=np.abs(x)
            rows.append({"instrument":name,"date_index":k,"abs_median":float(np.quantile(a,.5)),"abs_p95":float(np.quantile(a,.95)),
                "abs_p99":float(np.quantile(a,.99)),"abs_max":float(a.max()),"signed_mean":float(x.mean()),"signed_std":float(x.std(ddof=1))})
    return rows


def main():
    cfg_path=Path("configs/heston_nocost_pilot.yaml");cfg=yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    torch.set_num_threads(int(cfg["torch_num_threads"]));root=Path("results/heston_controlled_pilot");root.mkdir(parents=True,exist_ok=True)
    (root/"config.yaml").write_text(cfg_path.read_text(encoding="utf-8"),encoding="utf-8")
    start=time.perf_counter();pools={split:_simulate(cfg,split) for split in ("train","val","test")}
    h=cfg["heston"];T=cfg["T"];K=cfg["strike"];n=cfg["n_steps"];price=heston_call_price(cfg["s0"],K,T,h["v0"],h["alpha"],h["b"],h["rho"],h["sigma"])
    tr=pools["train"];xtr=np.log(tr["S"][:,:n,0]/K);vtr=tr["V"][:,:n]
    x_range=(float(xtr.min()),float(xtr.max()));v_range=(float(vtr.min()),float(vtr.max()))
    params={**h,"T":T,"K":K,"s0":cfg["s0"]}
    states=_validation_states(pools["val"],cfg,cfg["seed"]+56031)
    ks=np.array([a for a,b in states]);ids=np.array([b for a,b in states])
    val_tau=T-ks*T/n;val_s=pools["val"]["S"][ids,ks,0];val_v=pools["val"]["V"][ids,ks]
    ds_ref,dv_ref=heston_greeks(val_tau,val_s,val_v,K,h["alpha"],h["b"],h["rho"],h["sigma"])
    val_ref=np.column_stack((ds_ref,dv_ref/(-np.expm1(-h["alpha"]*val_tau)/h["alpha"])))
    grids={};grid_reports={}
    for name,spacing in (("baseline","piecewise"),("adaptive_atm","atm_adaptive")):
        spec=cfg["grid_candidates"]["piecewise_41x25"]
        grid=build_grid(params,n,x_range=x_range,v_range=v_range,n_x=int(spec["n_x"]),n_v=int(spec["n_v"]),
            spacing=spacing,transforms=("raw","asinh"),cache_dir="checkpoints/heston_delta_grid")
        report,_,_=_grid_error(grid,pools["val"],states,cfg,reference=val_ref);grids[name]=grid;grid_reports[name]=report
    # Selection uses the sum of per-Greek median absolute error after scaling
    # each coordinate by its own validation median absolute reference.
    scores={}
    for name,r in grid_reports.items():
        scales=[]
        for j,key in enumerate(("stock_delta","variance_swap_delta")):
            ref=np.abs(val_ref[:,j])
            scales.append(max(float(np.median(ref)),1e-8))
        scores[name]=sum(grid_reports[name]["by_greek"][key]["median_abs"]/scales[j] for j,key in enumerate(("stock_delta","variance_swap_delta")))
    selected_name=min(scores,key=scores.get);selected=grids[selected_name]
    (root/"grid_validation.json").write_text(json.dumps({"training_x_range":x_range,"training_v_range":v_range,
        "validation_state_count":len(states),"scores":scores,"selected":selected_name,"reports":grid_reports},indent=2,default=_json_default),encoding="utf-8")

    # Same fixed pilot data and same initialization seed for each architecture.
    features={name:make_features_heston(torch.as_tensor(p["S"],dtype=torch.float32),torch.as_tensor(p["V"],dtype=torch.float32),cfg["s0"],h["b"])
              for name,p in pools.items()}
    z={name:european_call(p["S"][:,-1,0],K) for name,p in pools.items()}
    candidates={"joint_raw25":(2,(1.,25.),None),"joint_norm25":(2,(1.,25.),(1.,25.)),
                "joint_raw10":(2,(1.,10.),None),"joint_norm10":(2,(1.,10.),(1.,25.)),
                "stock_only_norm10":(1,(1.,),(1.,))}
    models={};candidate_metrics={};histories={}
    for name,(d,out_scale,rec_scale) in candidates.items():
        torch.manual_seed(int(cfg["seed"]))
        model=DeepHedge(n,2,d,recurrent=True,output_scale=out_scale,normalization="layernorm",recurrent_scale=rec_scale)
        run_cfg={**cfg,"run_name":f"heston_controlled_{name}","risk":"mse","p0":price,"cost_eps":0.,
            "normalization":"layernorm","output_scale":list(out_scale),"recurrent_scale":None if rec_scale is None else list(rec_scale),
            "results_dir":"results","checkpoints_dir":"checkpoints"}
        (root/f"{name}_config.yaml").write_text(yaml.safe_dump(run_cfg,sort_keys=False),encoding="utf-8")
        ptr= pools["train"]["S"] if d==2 else pools["train"]["S"][:,:,:1]
        pva= pools["val"]["S"] if d==2 else pools["val"]["S"][:,:,:1]
        best,_,hist=train(model,ptr,features["train"],z["train"],pva,features["val"],z["val"],run_cfg)
        models[name]=best;histories[name]=hist
        with torch.no_grad():
            train_delta=best(features["train"]).cpu().numpy();val_delta=best(features["val"]).cpu().numpy()
        candidate_metrics[name]={"best_validation_mse":hist["best_val_objective"],"initial_validation_mse":hist["val_objective"][0],
            "final_validation_mse":hist["val_objective"][-1],"best_iteration":hist["eval_iteration"][int(np.argmin(hist["val_objective"]))],
            "train_mse":evaluate_strategy(ptr,train_delta,z["train"],price,0.,.95,.1)["mean_squared_hedging_error"],
            "validation":evaluate_strategy(pva,val_delta,z["val"],price,0.,.95,.1),
            "train_holdings":summarize_holdings(train_delta),"validation_holdings":summarize_holdings(val_delta),
            "train_date_quantiles":_holding_table(train_delta),"validation_date_quantiles":_holding_table(val_delta),
            "train_max_abs_by_instrument":np.max(np.abs(train_delta),axis=(0,1)).tolist(),
            "validation_max_abs_by_instrument":np.max(np.abs(val_delta),axis=(0,1)).tolist(),
            "gradient_norm_p95":float(np.quantile(hist["grad_norm"],.95)),"gradient_norm_max":float(max(hist["grad_norm"]))}

    joint_winner=min((x for x in candidates if x.startswith("joint_")),key=lambda x:candidate_metrics[x]["best_validation_mse"])
    stock_winner="stock_only_norm10"
    selected_models=["joint_raw25",joint_winner,stock_winner]
    # Only now evaluate these validation-selected candidates on the held-out test pool.
    test=pools["test"];zt=z["test"];test_results={};test_deltas={}
    for name in dict.fromkeys(selected_models):
        model=models[name];d=model(features["test"]).detach().cpu().numpy();test_deltas[name]=d
        price_paths=test["S"] if d.shape[-1]==2 else test["S"][:,:,:1]
        test_results[name]={"metrics":evaluate_strategy(price_paths,d,zt,price,0.,.95,.1),"holdings":summarize_holdings(d),
                            "date_quantiles":_holding_table(d),"max_abs_by_instrument":np.max(np.abs(d),axis=(0,1)).tolist(),
                            "mean_pnl_se":float(np.std(terminal_pnl(torch.as_tensor(price_paths),torch.as_tensor(d),torch.as_tensor(zt),price,0.).numpy(),ddof=1)/np.sqrt(len(zt)))}
    # Baseline post-hoc ablation from the joint baseline predictions, distinct
    # from a separately optimized stock-only model.
    joint_delta=test_deltas["joint_raw25"]
    stock_only_posthoc=joint_delta.copy();stock_only_posthoc[:,:,1]=0.
    test_results["joint_raw25_posthoc_stock_only"]={"metrics":evaluate_strategy(test["S"],stock_only_posthoc,zt,price,0.,.95,.1),
        "holdings":summarize_holdings(stock_only_posthoc),"note":"zeroed variance-swap position of joint model; not retrained"}

    # Paired direct-vs-interpolation impact is a diagnostic on a larger held-out
    # sample after grid choice is frozen, not a grid-selection signal.
    rng=np.random.default_rng(cfg["seed"]+70231);vmean=test["V"][:,:n].mean(1);low=np.argsort(vmean)[:50]
    rest=np.setdiff1d(np.arange(len(vmean)),low);ids=np.r_[low,rng.choice(rest,50,replace=False)]
    paired=_pnl_error(selected,test,cfg,price,ids)
    baseline_delta=model_delta_heston(test["S"],test["V"],params,grid=selected,out_of_grid="direct")
    test_results["heston_delta_selected_grid"]={"metrics":evaluate_strategy(test["S"],baseline_delta,zt,price,0.,.95,.1),
        "holdings":summarize_holdings(baseline_delta),"out_of_grid_direct_fallback_states":selected.last_out_of_grid_count}

    output={"config":cfg,"split_seeds":cfg["split_seeds"],"price":price,"grid_selection":selected_name,
      "grid_validation_scores":scores,"grid_validation":grid_reports,"paired_direct_grid_pnl":paired,
      "candidate_selection_by_validation":{"joint_winner":joint_winner,"stock_only_winner":stock_winner,
          "test_evaluated_models":list(dict.fromkeys(selected_models))},
      "candidate_metrics_train_validation":candidate_metrics,"test_results":test_results,
      "runtime_seconds":time.perf_counter()-start}
    (root/"metrics.json").write_text(json.dumps(output,indent=2,default=_json_default),encoding="utf-8")
    (root/"training_histories.json").write_text(json.dumps(histories,indent=2,default=_json_default),encoding="utf-8")
    with (root/"holdings_by_date.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["model","split","instrument","date_index","abs_median","abs_p95","abs_p99","abs_max","signed_mean","signed_std"]);writer.writeheader()
        for name,m in candidate_metrics.items():
            for split,key in (("train","train_date_quantiles"),("val","validation_date_quantiles")):
                for row in m[key]:writer.writerow({"model":name,"split":split,**row})
        for name,result in test_results.items():
            for row in result.get("date_quantiles",[]):writer.writerow({"model":name,"split":"test",**row})
    fig,ax=plt.subplots(figsize=(8,4))
    for name,hist in histories.items():ax.plot(hist["eval_iteration"],hist["val_objective"],marker=".",label=name)
    ax.set_xlabel("iteration");ax.set_ylabel("validation MSE");ax.legend(fontsize=7);fig.tight_layout();fig.savefig(root/"validation_curves.png",dpi=150);plt.close(fig)
    print(json.dumps({"grid_selection":selected_name,"grid_scores":scores,"paired_direct_grid_pnl":paired,
      "selected_models":output["candidate_selection_by_validation"],"model_validation":{k:{"train_mse":v["train_mse"],"val_mse":v["best_validation_mse"],"val_metrics":v["validation"],"val_max_abs":v["validation_max_abs_by_instrument"]} for k,v in candidate_metrics.items()},
      "test_results":{k:v.get("metrics") for k,v in test_results.items()},"runtime_seconds":output["runtime_seconds"],"artifacts":str(root)},indent=2,default=_json_default))


if __name__=="__main__":main()
