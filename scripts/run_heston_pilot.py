"""Run the 2k/1k/2k Heston pilot and compare grids/normalizations only."""
from __future__ import annotations

import copy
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


def peak_rss_mb():
    import os
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_=[("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD),
              ("PeakWorkingSetSize",ctypes.c_size_t),("WorkingSetSize",ctypes.c_size_t),
              ("QuotaPeakPagedPoolUsage",ctypes.c_size_t),("QuotaPagedPoolUsage",ctypes.c_size_t),
              ("QuotaPeakNonPagedPoolUsage",ctypes.c_size_t),("QuotaNonPagedPoolUsage",ctypes.c_size_t),
              ("PagefileUsage",ctypes.c_size_t),("PeakPagefileUsage",ctypes.c_size_t)]
        p=PMC();p.cb=ctypes.sizeof(p);kernel=ctypes.WinDLL("kernel32",use_last_error=True);ps=ctypes.WinDLL("psapi",use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE;f=ps.GetProcessMemoryInfo
        f.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD];f.restype=wintypes.BOOL
        if not f(kernel.GetCurrentProcess(),ctypes.byref(p),p.cb):raise ctypes.WinError(ctypes.get_last_error())
        return p.PeakWorkingSetSize/1024**2
    import resource
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value/(1024**2 if value>10**7 else 1024)


def _validation_states(pool, cfg):
    """Stratified oversample: 3 low-decile plus 1 median-variance state/date."""
    n=cfg["n_steps"];T=cfg["T"];rng=np.random.default_rng(cfg["seed"]+8981)
    rows=[];cols=[]
    for k in range(n):
        var=pool["V"][:,k];order=np.argsort(var);low=order[:max(20,len(var)//10)];mid=order[len(var)//2:len(var)//2+max(20,len(var)//10)]
        rows.extend(rng.choice(low,3,replace=False));cols.extend([k]*3)
        rows.extend(rng.choice(mid,1,replace=False));cols.append(k)
    rows=np.asarray(rows);cols=np.asarray(cols)
    return rows,cols,cfg["T"]-cols*cfg["T"]/n,pool["S"][rows,cols,0],pool["V"][rows,cols]


def _error_report(grid, states, reference, alpha, h, *, mode="warn"):
    rows,cols,tau,spots,variance=states
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        approx=grid.evaluate(tau,spots,variance,out_of_grid=mode)
    valid=np.isfinite(approx).all(axis=1); err=np.abs(approx-reference)
    result={"n_states":len(tau),"out_of_grid":int((~valid).sum()),"warnings":[str(w.message) for w in caught],"greeks":{}}
    for j,name,threshold in ((0,"stock_delta",.05),(1,"variance_swap_delta",1.)):
        e=err[valid,j]; ref=np.abs(reference[valid,j]); meaningful=ref>threshold
        rel=e[meaningful]/ref[meaningful]
        result["greeks"][name]={"n_in_domain":int(valid.sum()),"mean_abs":float(e.mean()),"median_abs":float(np.median(e)),
          "p95_abs":float(np.quantile(e,.95)),"max_abs":float(e.max()),"relative_reference_threshold":threshold,
          "n_relative":int(meaningful.sum()),"mean_relative":float(rel.mean()) if len(rel) else None,
          "median_relative":float(np.median(rel)) if len(rel) else None,"p95_relative":float(np.quantile(rel,.95)) if len(rel) else None,
          "max_relative":float(rel.max()) if len(rel) else None,"strata":{}}
        strata={"short_tau_le_5d":tau<=5/365,"tau_5_to_15d":(tau>5/365)&(tau<=15/365),
                "long_tau_gt_15d":tau>15/365,"low_variance_q1":variance<=np.quantile(variance,.25)}
        for label,mask0 in strata.items():
            mask=mask0&valid
            if not mask.any():continue
            use=mask&(np.abs(reference[:,j])>threshold);r=e[mask[valid]]
            rr=np.abs(approx[use,j]-reference[use,j])/np.abs(reference[use,j]) if use.any() else np.array([])
            result["greeks"][name]["strata"][label]={"n":int(mask.sum()),"mean_abs":float(r.mean()),"median_abs":float(np.median(r)),
              "p95_abs":float(np.quantile(r,.95)),"max_abs":float(r.max()),"n_relative":int(use.sum()),
              "median_relative":float(np.median(rr)) if rr.size else None,"p95_relative":float(np.quantile(rr,.95)) if rr.size else None}
    return result,approx


@torch.no_grad()
def _mode_gap(model, features):
    ev=copy.deepcopy(model).eval(); tr=copy.deepcopy(model).train()
    de=ev(features);dt=tr(features);gap=(de-dt).abs()
    return {"mean_abs":float(gap.mean()),"p95_abs":float(torch.quantile(gap.reshape(-1),.95)),
            "max_abs":float(gap.max()),"eval_max_abs_holding":float(de.abs().max()),
            "train_max_abs_holding":float(dt.abs().max())}


def _bn_stats(model):
    values=[x.running_var.detach().cpu().flatten() for x in model.modules() if isinstance(x,torch.nn.BatchNorm1d)]
    if not values:return None
    x=torch.cat(values)
    return {"running_var_min":float(x.min()),"running_var_median":float(x.median()),"running_var_max":float(x.max())}


def main():
    cfg_path=Path("configs/heston_nocost_pilot.yaml");cfg=yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    root=Path("results")/"heston_nocost_stage2_pilot";root.mkdir(parents=True,exist_ok=True)
    (root/"base_config.yaml").write_text(cfg_path.read_text(encoding="utf-8"),encoding="utf-8")
    torch.set_num_threads(cfg["torch_num_threads"]);T=cfg["T"];n=cfg["n_steps"];h=cfg["heston"];s0=cfg["s0"];K=cfg["strike"]
    timings={};t0=time.perf_counter();pools={}
    for split in ("train","val","test"):
        pools[split]=simulate_heston(cfg[f"n_{split}_paths"],n,T,s0,h["v0"],h["alpha"],h["b"],h["rho"],h["sigma"],
          make_rng(cfg["split_seeds"][split],split),integral_rule=cfg["integral_rule"],n_substeps=cfg["n_substeps"])
    timings["simulation_seconds"]=time.perf_counter()-t0

    # Domain and grid selection use the training pool only.
    tr=pools["train"];train_x=np.log(tr["S"][:,:n,0]/K);train_v=tr["V"][:,:n]
    ranges={"training_x_minmax":[float(train_x.min()),float(train_x.max())],"training_v_minmax":[float(train_v.min()),float(train_v.max())]}
    params={**h,"T":T,"K":K,"s0":s0}
    states=_validation_states(pools["val"],cfg);rows,cols,tau,spots,variance=states
    t0=time.perf_counter();ds,dv=heston_greeks(tau,spots,variance,K,h["alpha"],h["b"],h["rho"],h["sigma"])
    ref=np.column_stack((ds,dv/(-np.expm1(-h["alpha"]*tau)/h["alpha"])))
    timings["validation_direct_greeks_seconds"]=time.perf_counter()-t0

    candidates={}
    grid_specs=cfg["grid_candidates"]
    grids={}
    for label,spec in grid_specs.items():
        nx,nv,spacing=int(spec["n_x"]),int(spec["n_v"]),spec["spacing"]
        t0=time.perf_counter();g=build_grid(params,n,x_range=tuple(ranges["training_x_minmax"]),v_range=tuple(ranges["training_v_minmax"]),
          n_x=nx,n_v=nv,spacing=spacing,cache_dir="checkpoints/heston_delta_grid")
        timings[f"{label}_build_seconds"]=time.perf_counter()-t0;grids[label]=g
        candidates[label],_= _error_report(g,states,ref,.95,h)
    refined_spec=grid_specs["piecewise_41x25"]
    for transform in ("raw","asinh"):
        g=build_grid(params,n,x_range=tuple(ranges["training_x_minmax"]),v_range=tuple(ranges["training_v_minmax"]),
          n_x=int(refined_spec["n_x"]),n_v=int(refined_spec["n_v"]),spacing=refined_spec["spacing"],transforms=(transform,transform),cache_dir="checkpoints/heston_delta_grid")
        candidates[f"piecewise_41x25_{transform}"] ,_= _error_report(g,states,ref,.95,h)
        grids[f"piecewise_41x25_{transform}"]=g
    # Select each Greek's coordinate using only validation states.
    stock_transform=min(("raw","asinh"),key=lambda t:candidates[f"piecewise_41x25_{t}"]["greeks"]["stock_delta"]["mean_abs"])
    var_transform=min(("raw","asinh"),key=lambda t:candidates[f"piecewise_41x25_{t}"]["greeks"]["variance_swap_delta"]["median_relative"])
    selected=build_grid(params,n,x_range=tuple(ranges["training_x_minmax"]),v_range=tuple(ranges["training_v_minmax"]),
      n_x=int(refined_spec["n_x"]),n_v=int(refined_spec["n_v"]),spacing=refined_spec["spacing"],transforms=(stock_transform,var_transform),cache_dir="checkpoints/heston_delta_grid")
    (root/"interpolation_selection.json").write_text(json.dumps({"candidate_validation_errors":candidates,
      "selected_transforms":[stock_transform,var_transform],"training_bounds_only":ranges},indent=2),encoding="utf-8")

    test=pools["test"];Z=european_call(test["S"][:,-1,0],K);q=heston_call_price(s0,K,T,h["v0"],h["alpha"],h["b"],h["rho"],h["sigma"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0=time.perf_counter();delta=model_delta_heston(test["S"],test["V"],params,grid=selected,out_of_grid="direct")
        timings["selected_grid_test_seconds"]=time.perf_counter()-t0
    test_oog=selected.last_out_of_grid_count

    # Estimate pathwise Greek interpolation impact with direct Greeks on a
    # fixed diagnostic subset, after the validation-based method is frozen.
    srng=np.random.default_rng(cfg["seed"]+1321);low=np.argsort(test["V"][:,:n].mean(axis=1))[:10]
    other=np.setdiff1d(np.arange(cfg["n_test_paths"]),low);ids=np.r_[low,srng.choice(other,10,replace=False)]
    ssub=test["S"][ids];vsub=test["V"][ids,:n];taussub=np.broadcast_to(T-np.arange(n)*T/n,vsub.shape)
    t0=time.perf_counter();d0=selected.evaluate(taussub,ssub[:,:n,0],vsub,out_of_grid="direct")
    ds0,dv0=heston_greeks(taussub,ssub[:,:n,0],vsub,K,h["alpha"],h["b"],h["rho"],h["sigma"])
    pnl_direct_greek_seconds=time.perf_counter()-t0
    direct=np.stack((ds0,dv0/(-np.expm1(-h["alpha"]*taussub)/h["alpha"])),axis=-1)
    pnl_interp=terminal_pnl(torch.tensor(ssub),torch.tensor(d0),torch.tensor(european_call(ssub[:,-1,0],K)),q,0.).numpy()
    pnl_direct=terminal_pnl(torch.tensor(ssub),torch.tensor(direct),torch.tensor(european_call(ssub[:,-1,0],K)),q,0.).numpy()
    contrib=(direct-d0)*(ssub[:,1:,:]-ssub[:,:-1,:]);piece=contrib.sum(axis=1)
    pnl_impact={"paths":len(ids),"selection":"10 lowest train-independent test path average variances plus 10 random test paths; not used for selection",
      "direct_greek_runtime_seconds":pnl_direct_greek_seconds,
      "paired_direct_minus_interpolated_pnl_rms":float(np.sqrt(np.mean((pnl_direct-pnl_interp)**2)),),
      "paired_direct_minus_interpolated_pnl_max_abs":float(np.max(np.abs(pnl_direct-pnl_interp))),
      "stock_delta_pnl_correction_rms":float(np.sqrt(np.mean(piece[:,0]**2))),
      "variance_delta_pnl_correction_rms":float(np.sqrt(np.mean(piece[:,1]**2))),
      "interpolated_pnl_std":float(pnl_interp.std(ddof=1)),"direct_pnl_std":float(pnl_direct.std(ddof=1))}

    # Compare baseline BN, calibrated BN and LayerNorm on identical pools.
    xtr=make_features_heston(torch.from_numpy(pools["train"]["S"]),torch.from_numpy(pools["train"]["V"]),s0,h["b"]).float()
    xval=make_features_heston(torch.from_numpy(pools["val"]["S"]),torch.from_numpy(pools["val"]["V"]),s0,h["b"]).float()
    xtest=make_features_heston(torch.from_numpy(test["S"]),torch.from_numpy(test["V"]),s0,h["b"]).float()
    ztr=european_call(pools["train"]["S"][:,-1,0],K);zval=european_call(pools["val"]["S"][:,-1,0],K)
    train_variants={"batchnorm_uncalibrated":("batchnorm",False,None),
      "batchnorm_calibrated":("batchnorm",True,None),"batchnorm_calibrated_clip100":("batchnorm",True,100.),
      "layernorm":("layernorm",False,None)}
    models={};training={};model_metrics={}
    for name,(normalization,calibrate,clip_norm) in train_variants.items():
        torch.manual_seed(cfg["seed"]);model=DeepHedge(n,2,2,recurrent=True,output_scale=cfg["output_scale"],normalization=normalization)
        run_cfg={**cfg,"run_name":f"heston_nocost_pilot_{name}","normalization":normalization,"calibrate_batchnorm":calibrate,
          "p0":q,"results_dir":"results","checkpoints_dir":"checkpoints"}
        if clip_norm is not None:run_cfg["grad_clip_norm"]=clip_norm
        rdir=Path("results")/run_cfg["run_name"];rdir.mkdir(parents=True,exist_ok=True)
        (rdir/"config.yaml").write_text(yaml.safe_dump(run_cfg,sort_keys=False),encoding="utf-8")
        t0=time.perf_counter();best,_,hist=train(model,pools["train"]["S"],xtr,ztr,pools["val"]["S"],xval,zval,run_cfg)
        timings[f"{name}_training_seconds"]=time.perf_counter()-t0
        models[name]=best;training[name]={"initial_val":hist["val_objective"][0],"best_val":hist["best_val_objective"],
          "final_val":hist["val_objective"][-1],"best_iteration":int(hist["eval_iteration"][int(np.argmin(hist["val_objective"]))]),
          "gradient_norm_max":float(max(hist["grad_norm"])),"gradient_norm_p95":float(np.quantile(hist["grad_norm"],.95)),
          "gradient_norm_after_clip_max":float(max(hist["grad_norm_after_clip"])),
          "gradient_max_abs_max":float(max(hist["grad_max_abs"])),"best_model_train_eval_gap":_mode_gap(best,xval),
          "best_model_batchnorm_stats":_bn_stats(best),"validation_holding_abs_quantiles":hist["val_holding_abs_quantiles"][int(np.argmin(hist["val_objective"]))],
          "history":hist}
        dtest=best(xtest).detach().cpu().numpy()
        model_metrics[name]={"test":evaluate_strategy(test["S"],dtest,Z,q,0.,.95,.1),"holdings":summarize_holdings(dtest)}
        model_metrics[name]["test"]["mean_pnl_se"]=model_metrics[name]["test"]["std_pnl"]/np.sqrt(len(Z))

    strategies={"no_hedge":evaluate_strategy(test["S"],np.zeros_like(delta),Z,q,0.,.95,.1),
                "heston_delta_selected_grid":evaluate_strategy(test["S"],delta,Z,q,0.,.95,.1)}
    for k,v in strategies.items():v["mean_pnl_se"]=v["std_pnl"]/np.sqrt(len(Z))
    out={"config":cfg,"seeds":cfg["split_seeds"],"price":q,"training_only_grid_bounds":ranges,
      "grid_validation_candidates":candidates,"selected_transforms":[stock_transform,var_transform],
      "test_out_of_grid_states_directly_evaluated":test_oog,"test_out_of_grid_warning_count":len(caught),
      "interpolation_pnl_impact":pnl_impact,"strategies":strategies,"training_variants":training,
      "deep_model_test_metrics":model_metrics,"timings_seconds":timings,"peak_process_rss_mb":peak_rss_mb()}
    (root/"metrics.json").write_text(json.dumps(out,indent=2,default=lambda x:float(x) if isinstance(x,np.floating) else x),encoding="utf-8")
    fig,ax=plt.subplots(figsize=(8,4))
    for name,item in training.items():ax.plot(item["history"]["eval_iteration"],item["history"]["val_objective"],marker="o",label=name)
    ax.set_xlabel("iteration");ax.set_ylabel("validation MSE");ax.set_yscale("symlog",linthresh=1);ax.legend();fig.tight_layout();fig.savefig(root/"training_curves.png",dpi=150);plt.close(fig)
    labels=list(strategies)+list(model_metrics)
    means=[(strategies[k] if k in strategies else model_metrics[k]["test"])["mean_pnl"] for k in labels]
    ses=[(strategies[k] if k in strategies else model_metrics[k]["test"])["mean_pnl_se"] for k in labels]
    fig,ax=plt.subplots(figsize=(10,4));ax.bar(labels,means,yerr=ses,capsize=3);ax.axhline(0,color="black",lw=.8)
    ax.set_ylabel("Test mean P&L ± MC SE");ax.tick_params(axis="x",rotation=25);fig.tight_layout();fig.savefig(root/"test_pnl_comparison.png",dpi=150);plt.close(fig)
    brief={k:v for k,v in out.items() if k not in ("training_variants","grid_validation_candidates")}
    brief["grid_validation_candidates"]={k:v["greeks"] for k,v in candidates.items()}
    brief["training_variants"]={k:{x:v[x] for x in ("initial_val","best_val","final_val","best_iteration","gradient_norm_max","gradient_norm_p95","gradient_norm_after_clip_max","best_model_train_eval_gap","best_model_batchnorm_stats")}
       for k,v in training.items()}
    print(json.dumps(brief,indent=2,default=lambda x:float(x) if isinstance(x,np.floating) else x))


if __name__=="__main__":main()
