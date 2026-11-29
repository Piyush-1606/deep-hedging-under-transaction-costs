"""Controlled Stage 7 transaction-cost-aware Heston pilot.

Uses the Stage 5 architecture and accounting conventions, but stores every
configuration, checkpoint and result in results/heston_stage7_cost_pilot.
The test pool is generated only after all candidate checkpoints are frozen.
"""
from __future__ import annotations
import hashlib, json, os, platform, time, warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from deephedge.benchmarks.heston_delta_grid import build_grid, model_delta_heston
from deephedge.models.features import make_features_heston
from deephedge.models.strategy import DeepHedge
from deephedge.payoffs import european_call
from deephedge.portfolio import terminal_pnl_breakdown
from deephedge.pricing.heston_exact import heston_call_price
from deephedge.risk import empirical_cvar
from deephedge.simulators.heston import simulate_heston
from deephedge.train import train
from deephedge.utils.seeding import make_rng

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"/"heston_stage7_cost_pilot"
EPSILONS=(0.0,0.0001,0.0005,0.0010,0.0025)
SEED=314159
TURNOVER_REG=0.05

def js(obj):
    if isinstance(obj,dict):return {str(k):js(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [js(x) for x in obj]
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,(np.integer,np.floating)):return obj.item()
    if isinstance(obj,Path):return str(obj)
    if isinstance(obj,torch.Tensor):return obj.detach().cpu().tolist()
    return obj

def simulate(cfg,split):
    h=cfg["heston"]
    return simulate_heston(cfg[f"n_{split}_paths"],cfg["n_steps"],cfg["T"],cfg["s0"],h["v0"],h["alpha"],h["b"],h["rho"],h["sigma"],make_rng(SEED,split),integral_rule=cfg["integral_rule"],n_substeps=cfg["n_substeps"])

def model(seed,n_steps):
    torch.manual_seed(seed)
    return DeepHedge(n_steps,2,2,recurrent=True,output_scale=(1.,25.),recurrent_scale=(1.,25.),normalization="layernorm")

def breakdown(S,delta,Z,q,eps):
    return terminal_pnl_breakdown(torch.as_tensor(S,dtype=torch.float64),torch.as_tensor(delta,dtype=torch.float64),torch.as_tensor(Z,dtype=torch.float64),q,eps,liquidate_at_T=False)

def ci(x):
    a=np.asarray(x);se=float(a.std(ddof=1)/np.sqrt(a.size)) if a.size>1 else float("nan")
    return {"mean":float(a.mean()),"se":se,"ci95":[float(a.mean()-1.96*se),float(a.mean()+1.96*se)]}

def summarize(S,delta,Z,q,eps):
    r=breakdown(S,delta,Z,q,eps)
    gross=(-torch.as_tensor(Z,dtype=torch.float64)+q+r["gains"]).numpy()
    cost=r["costs"].numpy();net=r["pnl"].numpy();d=np.asarray(delta)
    previous=np.concatenate((np.zeros_like(d[:,:1]),d[:,:-1]),axis=1)
    turnover=np.abs(d-previous).sum(axis=1).mean(axis=0)
    absd=np.abs(d)
    return {"epsilon":float(eps),"epsilon_percent":float(eps*100),"mean_gross_pnl":float(gross.mean()),"mean_transaction_cost":float(cost.mean()),"mean_net_pnl":float(net.mean()),"mean_net_pnl_se":float(net.std(ddof=1)/np.sqrt(len(net))),"mean_net_pnl_ci95":[float(net.mean()-1.96*net.std(ddof=1)/np.sqrt(len(net))),float(net.mean()+1.96*net.std(ddof=1)/np.sqrt(len(net)))],"std_net_pnl":float(net.std(ddof=1)),"net_mse":float(np.mean(net**2)),"net_rmse":float(np.sqrt(np.mean(net**2))),"net_cvar95_loss":float(empirical_cvar(torch.as_tensor(-net),.95)),"net_cvar99_loss":float(empirical_cvar(torch.as_tensor(-net),.99)),"mean_stock_turnover":float(turnover[0]),"mean_variance_swap_turnover":float(turnover[1]),"mean_total_turnover":float(turnover.sum()),"stock_abs_p50":float(np.quantile(absd[:,:,0],.5)),"stock_abs_p95":float(np.quantile(absd[:,:,0],.95)),"stock_abs_max":float(absd[:,:,0].max()),"variance_swap_abs_p50":float(np.quantile(absd[:,:,1],.5)),"variance_swap_abs_p95":float(np.quantile(absd[:,:,1],.95)),"variance_swap_abs_max":float(absd[:,:,1].max()),"gross_pnl":gross,"transaction_costs":cost,"net_pnl":net}

def paired(x,y,label):
    d=np.asarray(x)-np.asarray(y);s=ci(d)
    return {"comparison":label,"mean_difference":s["mean"],"se":s["se"],"ci95":s["ci95"],"std_difference":float(d.std(ddof=1))}

def main():
    t_start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    base=yaml.safe_load((ROOT/"configs"/"heston_nocost_pilot.yaml").read_text())
    cfg={**base,"run_name":"heston_stage7_cost_pilot","seed":SEED,"split_seeds":{"train":SEED,"val":SEED,"test":SEED},"n_train_paths":2000,"n_val_paths":1000,"n_test_paths":2000,"n_steps":30,"n_substeps":16,"cost_rates":list(EPSILONS),"risk":"mse","batch_size":256,"lr":.005,"n_iters":100,"eval_every":10,"torch_num_threads":1,"normalization":"layernorm","output_scale":[1.,25.],"recurrent_scale":[1.,25.],"turnover_regularization":TURNOVER_REG,"position_regularization":0.,"liquidate_at_T":False,"cost_interpretation":"fractional proportional rate; e.g. 0.001 means 0.10 percent"}
    (OUT/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    hw={"python":platform.python_version(),"platform":platform.platform(),"processor":platform.processor(),"cpu_count":os.cpu_count(),"torch":torch.__version__,"numpy":np.__version__,"scipy":__import__("scipy").__version__,"device":"cpu"}
    (OUT/"hardware.json").write_text(json.dumps(hw,indent=2))
    (OUT/"seed_info.json").write_text(json.dumps({"seed":SEED,"streams":{"train":{"seed":SEED,"stream":"train","id":0},"validation":{"seed":SEED,"stream":"val","id":1},"test":{"seed":SEED,"stream":"test","id":2}},"all_splits_are_independent_streams":True},indent=2))

    print("Simulating fixed train/validation pools",flush=True)
    t=time.perf_counter();tr=simulate(cfg,"train");tv=simulate(cfg,"val");print(f"train + validation simulation: {time.perf_counter()-t:.1f}s",flush=True)
    h=cfg["heston"];q=float(heston_call_price(cfg["s0"],cfg["strike"],cfg["T"],h["v0"],h["alpha"],h["b"],h["rho"],h["sigma"]))
    cfg["p0_exact"]=q;(OUT/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    x=np.log(tr["S"][:,:,0]/cfg["strike"])
    grid=build_grid({**cfg,"K":cfg["strike"]},cfg["n_steps"],x_range=(float(x.min()),float(x.max())),v_range=(0.,float(tr["V"].max())),n_x=41,n_v=25,spacing="piecewise",transforms=("raw","asinh"),cache_dir=str(OUT/"grid_cache"))
    np.savez_compressed(OUT/"selected_grid.npz",taus=grid.taus,x_axes=np.array(grid.x_axes,dtype=object),sqrt_v_axis=grid.sqrt_v_axis,deltas=grid.deltas,transform_scales=grid.transform_scales)
    np.savez_compressed(OUT/"train_validation_paths.npz",S_train=tr["S"],V_train=tr["V"],S_val=tv["S"],V_val=tv["V"])
    train_S=torch.as_tensor(tr["S"],dtype=torch.float32);train_V=torch.as_tensor(tr["V"],dtype=torch.float32)
    val_S=torch.as_tensor(tv["S"],dtype=torch.float32);val_V=torch.as_tensor(tv["V"],dtype=torch.float32)
    ftr=make_features_heston(train_S,train_V,cfg["s0"],h["b"]);fval=make_features_heston(val_S,val_V,cfg["s0"],h["b"])
    ztr=torch.as_tensor(european_call(tr["S"][:,-1,0],cfg["strike"]),dtype=torch.float32)
    zval=torch.as_tensor(european_call(tv["S"][:,-1,0],cfg["strike"]),dtype=torch.float32)

    histories={};models={};val_summary={};selection={}
    for reg in (False,True):
        for eps in EPSILONS:
            label=f"{'regularized' if reg else 'plain'}_eps_{eps:g}"
            run_cfg={**cfg,"p0":q,"cost_eps":eps,"position_reg":0.,"turnover_reg":TURNOVER_REG if reg else 0.,"regularization_scale":[1.,25.],"run_name":label,"checkpoints_dir":str(OUT/"checkpoints"),"results_dir":str(OUT/"training_runs")}
            m=model(SEED,cfg["n_steps"]);print(f"Training {label} (epsilon={eps:g})",flush=True);tic=time.perf_counter()
            fitted,_,hist=train(m,train_S,ftr,ztr,val_S,fval,zval,run_cfg)
            print(f"  {time.perf_counter()-tic:.1f}s; selected iteration={int(hist['eval_iteration'][int(np.argmin(hist['val_objective']))])}; validation objective={hist['best_val_objective']:.7g}",flush=True)
            histories[label]=hist;models[label]=fitted
            # Validation breakdown is descriptive, never a second selection criterion.
            with torch.no_grad():dv=fitted(fval).cpu().numpy()
            val_summary[label]=summarize(tv["S"],dv,european_call(tv["S"][:,-1,0],cfg["strike"]),q,eps)
            val_summary[label].pop("gross_pnl");val_summary[label].pop("transaction_costs");val_summary[label].pop("net_pnl")
            selection[label]={"selected_iteration":int(hist["eval_iteration"][int(np.argmin(hist["val_objective"]))]),"best_validation_objective":hist["best_val_objective"],"epsilon":eps,"regularization":run_cfg["turnover_reg"]}
    (OUT/"training_histories.json").write_text(json.dumps(js(histories),indent=2))
    (OUT/"validation_metrics.json").write_text(json.dumps(val_summary,indent=2))
    (OUT/"selection_frozen.json").write_text(json.dumps({"selected_by":"minimum validation objective from fixed validation pool","models":selection,"test_generated":False},indent=2))

    # Test paths appear only after all validation selection is fixed.
    print("Simulating the common test pool",flush=True);tt=time.perf_counter();te=simulate(cfg,"test");print(f"test simulation: {time.perf_counter()-tt:.1f}s",flush=True)
    S=te["S"];V=te["V"];Z=european_call(S[:,-1,0],cfg["strike"])
    np.savez_compressed(OUT/"test_paths.npz",S=S,V=V,Z=Z)
    (OUT/"test_path_fingerprint.json").write_text(json.dumps({"sha256_S":hashlib.sha256(np.ascontiguousarray(S).view(np.uint8)).hexdigest(),"sha256_V":hashlib.sha256(np.ascontiguousarray(V).view(np.uint8)).hexdigest(),"n_paths":len(Z)},indent=2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",RuntimeWarning)
        ddelta=model_delta_heston(S,V,cfg,grid=grid,out_of_grid="direct")
    zero=np.zeros((len(Z),cfg["n_steps"],2),dtype=np.float32)
    ftest=make_features_heston(torch.as_tensor(S,dtype=torch.float32),torch.as_tensor(V,dtype=torch.float32),cfg["s0"],h["b"])
    deltas={"A_no_hedge":zero,"B_heston_delta":ddelta};
    for label,net in models.items():
        net.eval()
        with torch.no_grad():deltas[label]=net(ftest).cpu().numpy()
    # Zero-cost trained policy is an explicit control at every positive epsilon.
    zero_control="plain_eps_0"
    scenario_results={};all_pnls={};all_components={};all_deltas={}
    for eps in EPSILONS:
        scenario_results[str(eps)]={};all_pnls[str(eps)]={};all_components[str(eps)]={}
        labels=["A_no_hedge","B_heston_delta",f"plain_eps_{eps:g}",f"regularized_eps_{eps:g}"]
        if eps!=0:labels.append(zero_control)
        for label in labels:
            # Positions remain frozen by training choice; only evaluation epsilon changes.
            policy_eps=eps
            d=deltas[label];r=summarize(S,d,Z,q,policy_eps)
            all_pnls[str(eps)][label]=r.pop("net_pnl");all_components[str(eps)][label]={"gross_pnl":r.pop("gross_pnl"),"transaction_costs":r.pop("transaction_costs")}
            r["strategy"]=label;r["evaluation_epsilon"]=eps
            scenario_results[str(eps)][label]=r
            all_deltas[label]=d
    paired_rows=[]
    for eps in EPSILONS:
        key=str(eps);res=all_pnls[key]
        for a,b,label in ((f"plain_eps_{eps:g}","B_heston_delta","cost-aware plain minus frictionless Heston Delta"),(f"regularized_eps_{eps:g}",f"plain_eps_{eps:g}","regularized minus unregularized cost-aware")):
            paired_rows.append({"epsilon":eps,**paired(res[a],res[b],label)})
        if eps>0:paired_rows.append({"epsilon":eps,**paired(res[f"plain_eps_{eps:g}"],res[zero_control],"cost-aware plain minus zero-cost-trained policy under same evaluation costs")})
    result={"exact_initial_price":q,"test_paths":len(Z),"epsilon_definition":"fractional proportional rate","cost_rates":list(EPSILONS),"liquidate_at_T":False,"out_of_grid_count":grid.last_out_of_grid_count,"warnings":[str(w.message) for w in caught],"scenario_metrics":scenario_results,"paired_comparisons":paired_rows}
    (OUT/"test_metrics.json").write_text(json.dumps(result,indent=2))
    # Store pathwise arrays and gross/cost/net decomposition for reproducibility.
    payload={}
    for epskey,byname in all_pnls.items():
        for name,arr in byname.items():payload[f"net_eps_{epskey}_{name}"]=arr
        for name,comp in all_components[epskey].items():
            payload[f"gross_eps_{epskey}_{name}"]=comp["gross_pnl"];payload[f"cost_eps_{epskey}_{name}"]=comp["transaction_costs"]
    for name,d in all_deltas.items():payload[f"delta_{name}"]=d
    np.savez_compressed(OUT/"test_pathwise_results.npz",**payload)
    (OUT/"holding_turnover_diagnostics.json").write_text(json.dumps({e:{n:{k:v for k,v in r.items() if "turnover" in k or "stock_abs" in k or "variance_swap_abs" in k} for n,r in vals.items()} for e,vals in scenario_results.items()},indent=2))
    (OUT/"runtime_hardware.json").write_text(json.dumps({"elapsed_seconds":time.perf_counter()-t_start,"hardware":hw,"grid_out_of_grid_count":grid.last_out_of_grid_count},indent=2))
    plot_results(scenario_results,all_components,all_deltas)
    print_report(scenario_results,paired_rows,q,grid.last_out_of_grid_count,time.perf_counter()-t_start)

def plot_results(results,components,deltas):
    eps=[float(k) for k in results];x=np.asarray(eps)*100
    candidates=["A_no_hedge","B_heston_delta","plain_eps_0","plain_eps_0.0001","plain_eps_0.0005","plain_eps_0.001","plain_eps_0.0025","regularized_eps_0.0001","regularized_eps_0.0005","regularized_eps_0.001","regularized_eps_0.0025"]
    def vals(metric):
        out={}
        for label in candidates:
            y=[]
            for e in eps:
                r=results[str(e)];key=label
                if key not in r:
                    # Cost-aware models are evaluated only at their matching epsilon.
                    y.append(np.nan)
                else:y.append(r[key][metric])
            if np.isfinite(y).any():out[label]=y
        return out
    for metric,title,filename in (("net_mse","Net MSE","net_mse_vs_cost.png"),("mean_transaction_cost","Mean transaction costs","mean_cost_vs_cost.png"),("mean_total_turnover","Mean horizon turnover","turnover_vs_cost.png"),("net_cvar95_loss","CVaR 95% loss","cvar_vs_cost.png")):
        fig,ax=plt.subplots(figsize=(8,4))
        for label,y in vals(metric).items():ax.plot(x,y,marker="o",label=label)
        ax.set(xlabel="Transaction cost rate (%)",ylabel=title,title=f"{title} by evaluation cost");ax.legend(fontsize=6,ncol=2);fig.tight_layout();fig.savefig(OUT/filename,dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4));epskeys=list(results)
    for name in ("A_no_hedge","B_heston_delta","plain_eps_0","regularized_eps_0.0001","regularized_eps_0.0005","regularized_eps_0.001","regularized_eps_0.0025"):
        gross=[];cost=[];net=[]
        for e in epskeys:
            rr=results[e]
            if name not in rr:gross.append(np.nan);cost.append(np.nan);net.append(np.nan);continue
            gross.append(rr[name]["mean_gross_pnl"]);cost.append(rr[name]["mean_transaction_cost"]);net.append(rr[name]["mean_net_pnl"])
        axs[0].plot(np.asarray(eps)*100,gross,marker="o",label=name);axs[1].plot(np.asarray(eps)*100,cost,marker="o",label=name);axs[2].plot(np.asarray(eps)*100,net,marker="o",label=name)
    for ax,title in zip(axs,("Mean gross P&L","Mean transaction cost","Mean net P&L")):ax.set_xlabel("Cost rate (%)");ax.set_title(title)
    axs[0].legend(fontsize=5);fig.tight_layout();fig.savefig(OUT/"gross_cost_net.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for label in ("B_heston_delta","plain_eps_0","plain_eps_0.0001","plain_eps_0.0005","plain_eps_0.001","plain_eps_0.0025","regularized_eps_0.0001","regularized_eps_0.0005","regularized_eps_0.001","regularized_eps_0.0025"):
        if label not in deltas:continue
        d=np.abs(deltas[label]);axs[0].hist(d[:,:,0].ravel(),bins=70,density=True,histtype="step",label=label);axs[1].hist(d[:,:,1].ravel(),bins=70,density=True,histtype="step",label=label)
    axs[0].set_title("Absolute stock holdings");axs[1].set_title("Absolute variance-swap holdings");axs[0].set_xlabel("Units");axs[1].set_xlabel("Units");axs[0].legend(fontsize=5);axs[1].legend(fontsize=5);fig.tight_layout();fig.savefig(OUT/"holding_distributions.png",dpi=160);plt.close(fig)

def print_report(results,paired_rows,q,oog,runtime):
    print(f"\nq={q:.10f}; OOG test states={oog}; runtime={runtime:.1f}s")
    print("epsilon | strategy | gross mean | costs mean | net mean (SE) | net std | MSE | CVaR95/99 | turnover stock / var / total")
    for eps,rows in results.items():
        for name,r in rows.items():print(f"{float(eps):.4%} | {name} | {r['mean_gross_pnl']:.5f} | {r['mean_transaction_cost']:.5f} | {r['mean_net_pnl']:.5f} ({r['mean_net_pnl_se']:.5f}) | {r['std_net_pnl']:.5f} | {r['net_mse']:.5f} | {r['net_cvar95_loss']:.5f}/{r['net_cvar99_loss']:.5f} | {r['mean_stock_turnover']:.3f}/{r['mean_variance_swap_turnover']:.3f}/{r['mean_total_turnover']:.3f}")
    (OUT/"report.txt").write_text("Stage 7 results are in test_metrics.json, validation_metrics.json and training_histories.json. Figures: net_mse_vs_cost.png, mean_cost_vs_cost.png, turnover_vs_cost.png, cvar_vs_cost.png, gross_cost_net.png, holding_distributions.png.\n")
    print(f"Artifacts: {OUT}")

if __name__=="__main__":main()
