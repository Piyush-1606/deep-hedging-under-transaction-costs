"""Final 100k-path, zero-cost Heston benchmark with validation-frozen models.

The test split is simulated only after grid construction and both model
checkpoints have been frozen using training/validation data.
"""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from deephedge.benchmarks.heston_delta_grid import build_grid, model_delta_heston
from deephedge.evaluate import summarize_holdings
from deephedge.models.features import make_features_heston
from deephedge.models.strategy import DeepHedge
from deephedge.payoffs import european_call
from deephedge.portfolio import terminal_pnl_breakdown
from deephedge.pricing.heston_exact import heston_call_price
from deephedge.pricing.heston_greeks import heston_greeks
from deephedge.risk import empirical_cvar
from deephedge.simulators.heston import simulate_heston
from deephedge.train import train
from deephedge.utils.seeding import make_rng


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "heston_stage6_final"
SEED = 314159
N_SUBSTEPS = 16
N_DIRECT = 256


def jsonable(obj):
    if isinstance(obj, dict): return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)): return [jsonable(x) for x in obj]
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)): return obj.item()
    if isinstance(obj, Path): return str(obj)
    if isinstance(obj, torch.Tensor): return obj.detach().cpu().tolist()
    return obj


def simulate(cfg, split):
    h = cfg["heston"]
    return simulate_heston(cfg[f"n_{split}_paths"], cfg["n_steps"], cfg["T"], cfg["s0"], h["v0"], h["alpha"], h["b"], h["rho"], h["sigma"], make_rng(SEED, split), integral_rule=cfg["integral_rule"], n_substeps=cfg["n_substeps"])


def model_new(cfg, seed):
    torch.manual_seed(seed)
    return DeepHedge(cfg["n_steps"], 2, 2, recurrent=True, output_scale=(1., 25.), recurrent_scale=(1., 25.), normalization="layernorm")


def pnl(S, delta, Z, q):
    return terminal_pnl_breakdown(torch.as_tensor(S, dtype=torch.float64), torch.as_tensor(delta, dtype=torch.float64), torch.as_tensor(Z, dtype=torch.float64), q, 0.)


def metric_row(name, S, delta, Z, q):
    out = pnl(S, delta, Z, q)
    p = out["pnl"].cpu().numpy()
    n = p.size
    se = p.std(ddof=1) / np.sqrt(n)
    hold = np.asarray(delta)
    absq = np.quantile(np.abs(hold), [.5, .95], axis=(0, 1))
    mx = np.max(np.abs(hold), axis=(0, 1))
    trades = np.diff(np.concatenate([np.zeros_like(hold[:, :1]), hold], axis=1), axis=1)
    # Horizon turnover per path, then averaged over paths, by instrument.
    tq = np.mean(np.abs(trades).sum(axis=1), axis=0)
    return {"strategy": name, "n": n, "mean_pnl": float(p.mean()), "mean_pnl_se": float(se), "mean_pnl_ci95": [float(p.mean()-1.96*se), float(p.mean()+1.96*se)], "std_pnl": float(p.std(ddof=1)), "mse": float(np.mean(p*p)), "rmse": float(np.sqrt(np.mean(p*p))), "cvar95_loss": float(empirical_cvar(torch.as_tensor(-p), .95)), "cvar99_loss": float(empirical_cvar(torch.as_tensor(-p), .99)), "hold_abs_p50": absq[0].tolist(), "hold_abs_p95": absq[1].tolist(), "hold_abs_max": mx.tolist(), "mean_turnover_by_instrument": tq.tolist(), "mean_total_turnover": float(tq.sum()), "holdings": summarize_holdings(hold), "pnl_array": p}


def paired(a, b, label):
    d = a - b
    se = d.std(ddof=1) / np.sqrt(d.size)
    return {"comparison": label, "mean_difference": float(d.mean()), "se": float(se), "ci95": [float(d.mean()-1.96*se), float(d.mean()+1.96*se)], "std_difference": float(d.std(ddof=1))}


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load((ROOT / "configs" / "heston_nocost_pilot.yaml").read_text())
    cfg = dict(base)
    cfg.update({"run_name": "heston_stage6_final", "seed": SEED, "split_seeds": {k: SEED for k in ("train", "val", "test")}, "n_train_paths": 100000, "n_val_paths": 20000, "n_test_paths": 100000, "n_steps": 30, "n_substeps": N_SUBSTEPS, "cost_eps": 0., "risk": "mse", "batch_size": 256, "lr": .005, "n_iters": 100, "eval_every": 10, "torch_num_threads": 1, "output_scale": [1., 25.], "normalization": "layernorm", "recurrent_scale": [1., 25.], "grid_selected": "piecewise", "grid_n_x": 41, "grid_n_v": 25})
    (OUT / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (OUT / "seed_info.json").write_text(json.dumps({"entropy": SEED, "streams": {"train": "train", "validation": "val", "test": "test"}, "stream_ids": {"train": 0, "val": 1, "test": 2}}, indent=2))
    torch.set_num_threads(1)
    device_info = {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(), "torch": torch.__version__, "numpy": np.__version__, "scipy": __import__("scipy").__version__, "device": "cpu"}
    (OUT / "hardware.json").write_text(json.dumps(device_info, indent=2))

    print("Simulating training and validation pools...", flush=True)
    t0 = time.perf_counter(); train_pool = simulate(cfg, "train"); print(f"train simulation: {time.perf_counter()-t0:.1f}s", flush=True)
    t0 = time.perf_counter(); val_pool = simulate(cfg, "val"); print(f"validation simulation: {time.perf_counter()-t0:.1f}s", flush=True)
    q = float(heston_call_price(cfg["s0"], cfg["strike"], cfg["T"], cfg["heston"]["v0"], cfg["heston"]["alpha"], cfg["heston"]["b"], cfg["heston"]["rho"], cfg["heston"]["sigma"]))
    cfg["p0_exact"] = q
    (OUT / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    h = cfg["heston"]
    xr = np.log(train_pool["S"][:, :, 0] / cfg["strike"])
    grid = build_grid({**cfg, "K": cfg["strike"]}, cfg["n_steps"], x_range=(float(xr.min()), float(xr.max())), v_range=(0., float(train_pool["V"].max())), n_x=41, n_v=25, spacing="piecewise", transforms=("raw", "asinh"), cache_dir=str(OUT / "grid_cache"))
    np.savez_compressed(OUT / "selected_grid.npz", taus=grid.taus, x_axes=np.array(grid.x_axes, dtype=object), sqrt_v_axis=grid.sqrt_v_axis, deltas=grid.deltas, transform_scales=grid.transform_scales)
    np.savez_compressed(OUT / "training_validation_paths.npz", S_train=train_pool["S"], V_train=train_pool["V"], S_val=val_pool["S"], V_val=val_pool["V"])
    s0_t = torch.as_tensor(train_pool["S"], dtype=torch.float32); v0_t = torch.as_tensor(train_pool["V"], dtype=torch.float32)
    sv_t = torch.as_tensor(val_pool["S"], dtype=torch.float32); vv_t = torch.as_tensor(val_pool["V"], dtype=torch.float32)
    ftrain = make_features_heston(s0_t, v0_t, cfg["s0"], h["b"]); fval = make_features_heston(sv_t, vv_t, cfg["s0"], h["b"])
    ztrain = torch.as_tensor(european_call(s0_t[:, -1, 0], cfg["strike"]), dtype=torch.float32)
    zval = torch.as_tensor(european_call(sv_t[:, -1, 0], cfg["strike"]), dtype=torch.float32)
    histories = {}
    frozen = {}
    for label, turnover in (("C_unregularized", 0.), ("D_turnover_005", .05)):
        print(f"Training {label}...", flush=True)
        run_cfg = {**cfg, "p0": q, "position_reg": 0., "turnover_reg": turnover, "regularization_scale": [1., 25.], "run_name": f"stage6_{label}", "checkpoints_dir": str(OUT / "checkpoints"), "results_dir": str(OUT / "training_runs")}
        model = model_new(cfg, SEED)
        t0 = time.perf_counter()
        best, _, hist = train(model, s0_t, ftrain, ztrain, sv_t, fval, zval, run_cfg)
        print(f"{label} training: {time.perf_counter()-t0:.1f}s, best validation objective={min(hist['val_objective']):.8g}", flush=True)
        histories[label] = hist
        histories[label]["validation_mse_history"] = list(hist["val_objective"])
        torch.save({"model_state_dict": best.state_dict(), "config": run_cfg, "best_validation_objective": min(hist["val_objective"]), "torch_version": torch.__version__}, OUT / "checkpoints" / f"{label}_selected.pt")
        best.eval(); frozen[label] = best
    (OUT / "training_histories.json").write_text(json.dumps(jsonable(histories), indent=2))
    (OUT / "selection_frozen.json").write_text(json.dumps({"grid": "piecewise, bounds from train only", "model_selection": "best validation objective", "checkpoint_iteration": {k: int(np.argmin(v["val_objective"]) and v["eval_iteration"][int(np.argmin(v["val_objective"]))]) for k,v in histories.items()}, "test_simulated": False}, indent=2))

    # Test paths are created once, after grid/model choice is frozen.
    print("Simulating untouched final test paths once...", flush=True)
    t0 = time.perf_counter(); test_pool = simulate(cfg, "test"); print(f"test simulation: {time.perf_counter()-t0:.1f}s", flush=True)
    S = test_pool["S"]; V = test_pool["V"]; Z = european_call(S[:, -1, 0], cfg["strike"])
    np.savez_compressed(OUT / "test_paths.npz", S=S, V=V, Z=Z)
    (OUT / "test_path_fingerprint.json").write_text(json.dumps({"sha256_S": __import__("hashlib").sha256(np.ascontiguousarray(S).view(np.uint8)).hexdigest(), "sha256_V": __import__("hashlib").sha256(np.ascontiguousarray(V).view(np.uint8)).hexdigest(), "n_paths": len(Z)}, indent=2))
    print("Evaluating frozen strategies on common test paths...", flush=True)
    zero = np.zeros((len(Z), cfg["n_steps"], 2), dtype=np.float32)
    db = model_delta_heston(S, V, cfg, grid=grid, out_of_grid="direct")
    features_test = make_features_heston(torch.as_tensor(S, dtype=torch.float32), torch.as_tensor(V, dtype=torch.float32), cfg["s0"], h["b"])
    learned = {}
    with torch.no_grad():
        for label, model in frozen.items():
            model.eval(); chunks=[]
            for st in range(0, len(Z), 4096): chunks.append(model(features_test[st:st+4096]).cpu().numpy())
            learned[label] = np.concatenate(chunks)
    deltas = {"A_no_hedge": zero, "B_heston_delta_piecewise": db, **learned}
    rows = {name: metric_row(name, S, d, Z, q) for name, d in deltas.items()}
    p_arr = {k: v.pop("pnl_array") for k,v in rows.items()}
    comparisons = [paired(p_arr[a], p_arr[b], f"{a} minus {b}") for a,b in (("C_unregularized","B_heston_delta_piecewise"),("D_turnover_005","B_heston_delta_piecewise"),("D_turnover_005","C_unregularized"))]
    np.savez_compressed(OUT / "pnl_and_holdings.npz", **{f"pnl_{k}":p_arr[k] for k in p_arr}, **{f"delta_{k}":d for k,d in deltas.items()})
    (OUT / "test_metrics.json").write_text(json.dumps({"exact_initial_price": q, "metrics": rows, "paired_comparisons": comparisons, "grid_out_of_grid_count": grid.last_out_of_grid_count, "liquidate_at_T": False, "eps": 0.}, indent=2))
    (OUT / "holding_turnover_diagnostics.json").write_text(json.dumps({k:{"holdings":r["holdings"], "abs_p50":r["hold_abs_p50"], "abs_p95":r["hold_abs_p95"], "abs_max":r["hold_abs_max"], "mean_turnover_by_instrument":r["mean_turnover_by_instrument"], "mean_total_turnover":r["mean_total_turnover"]} for k,r in rows.items()}, indent=2))

    # Direct Greeks are a post-selection diagnostic on a deterministic subset.
    # Half variance-stratified (selected using test only for diagnosis), half
    # random; this subset never changes the already-frozen grid or models.
    rng = make_rng(SEED, "test"); nlow=N_DIRECT//2
    meanv=V[:,:-1].mean(axis=1); low=np.argsort(meanv)[:nlow]
    rand=rng.choice(len(Z), N_DIRECT-nlow, replace=False); ids=np.unique(np.r_[low,rand])
    ts=np.broadcast_to(cfg["T"]-np.arange(cfg["n_steps"])*cfg["T"]/cfg["n_steps"], (len(ids),cfg["n_steps"]))
    ssub=S[ids,:-1,0]; vsub=V[ids,:-1]
    ds,dv=heston_greeks(ts,ssub,vsub,cfg["strike"],h["alpha"],h["b"],h["rho"],h["sigma"])
    ddirect=np.stack((ds,dv/(-np.expm1(-h["alpha"]*ts)/h["alpha"])),axis=-1)
    dint=db[ids]
    greekerr={}
    for j,name in enumerate(("stock_delta","variance_swap_delta")):
        e=np.abs(dint[...,j]-ddirect[...,j]); ref=np.abs(ddirect[...,j]); mask=ref>max(float(np.median(ref))*1e-3,1e-8)
        greekerr[name]={"mean_abs":float(e.mean()),"median_abs":float(np.median(e)),"p95_abs":float(np.quantile(e,.95)),"max_abs":float(e.max()),"relative_median_where_meaningful":float(np.median(e[mask]/ref[mask])) if mask.any() else None,"n_relative":int(mask.sum())}
    subset_S=S[ids]; subset_Z=Z[ids]
    pnl_dir=pnl(subset_S,ddirect,subset_Z,q)["pnl"].numpy(); pnl_int=pnl(subset_S,dint,subset_Z,q)["pnl"].numpy()
    correction=ddirect-dint
    correction_stock=(correction[...,0]*(subset_S[:,1:,0]-subset_S[:,:-1,0])).sum(axis=1)
    correction_var=(correction[...,1]*(subset_S[:,1:,1]-subset_S[:,:-1,1])).sum(axis=1)
    direct_result={"n_subset":len(ids),"subset_selection":"128 lowest mean-variance test paths plus 128 seeded random test paths; diagnostic only, after model/grid freeze","greek_errors":greekerr,"direct_pnl_mean":float(pnl_dir.mean()),"interpolated_pnl_mean":float(pnl_int.mean()),"direct_vs_interpolated_pnl_difference":paired(pnl_dir,pnl_int,"direct minus interpolated"),"pnl_difference_std":float((pnl_dir-pnl_int).std(ddof=1)),"stock_correction_gain_mean":float(correction_stock.mean()),"variance_swap_correction_gain_mean":float(correction_var.mean()),"stock_correction_gain_std":float(correction_stock.std(ddof=1)),"variance_swap_correction_gain_std":float(correction_var.std(ddof=1)),"subset_ids":ids.tolist()}
    (OUT / "direct_greek_diagnostic.json").write_text(json.dumps(direct_result,indent=2))

    # Figures from the single final evaluation.
    colors=plt.cm.tab10(np.linspace(0,1,len(rows)))
    fig,ax=plt.subplots(figsize=(9,5))
    for (name,arr),color in zip(p_arr.items(),colors): ax.hist(arr,bins=100,density=True,histtype="step",lw=1.5,label=name,color=color,range=tuple(np.quantile(np.concatenate(list(p_arr.values())),[.005,.995])))
    ax.set(xlabel="Terminal P&L",ylabel="Density",title="Stage 6 common-path P&L distributions");ax.legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/"pnl_distributions.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(len(rows)); w=.34
    ax.bar(x-w/2,[r["cvar95_loss"] for r in rows.values()],w,label="CVaR 95%");ax.bar(x+w/2,[r["cvar99_loss"] for r in rows.values()],w,label="CVaR 99%");ax.set_xticks(x,[k.replace("_","\n") for k in rows],fontsize=7);ax.set_ylabel("Loss CVaR");ax.legend();fig.tight_layout();fig.savefig(OUT/"cvar_comparison.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(9,7),sharex=True)
    for label,d in deltas.items():
        for j,ax in enumerate(axs): ax.plot(np.arange(cfg["n_steps"]),np.quantile(np.abs(d[...,j]),.5,axis=0),label=f"{label} P50")
        axs[0].plot(np.arange(cfg["n_steps"]),np.quantile(np.abs(d[...,0]),.95,axis=0),ls="--",label=f"{label} P95")
        axs[1].plot(np.arange(cfg["n_steps"]),np.quantile(np.abs(d[...,1]),.95,axis=0),ls="--",label=f"{label} P95")
    axs[0].set_ylabel("|stock holding|");axs[1].set_ylabel("|variance-swap holding|");axs[1].set_xlabel("Trading date k");axs[0].legend(fontsize=6,ncol=2);axs[1].legend(fontsize=6,ncol=2);fig.tight_layout();fig.savefig(OUT/"holding_quantiles.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.bar(list(rows),[r["mean_turnover_by_instrument"][0] for r in rows.values()],label="Stock");ax.bar(list(rows),[r["mean_turnover_by_instrument"][1] for r in rows.values()],bottom=[r["mean_turnover_by_instrument"][0] for r in rows.values()],label="Variance swap");ax.tick_params(axis="x",rotation=30,labelsize=7);ax.set_ylabel("Mean unit turnover");ax.legend();fig.tight_layout();fig.savefig(OUT/"turnover_comparison.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));means=[c["mean_difference"] for c in comparisons];los=[m-c["ci95"][0] for m,c in zip(means,comparisons)];his=[c["ci95"][1]-m for m,c in zip(means,comparisons)];ax.errorbar(np.arange(len(means)),means,yerr=[los,his],fmt="o",capsize=4);ax.axhline(0,color="black",lw=.8);ax.set_xticks(np.arange(len(means)),[c["comparison"] for c in comparisons],rotation=20,ha="right",fontsize=7);ax.set_ylabel("Paired P&L difference (95% CI)");fig.tight_layout();fig.savefig(OUT/"paired_comparisons.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for label,hist in histories.items(): ax.plot(hist["eval_iteration"],hist["val_objective"],marker="o",label=label)
    ax.set(xlabel="Iteration",ylabel="Validation objective",title="Validation selection history");ax.legend();fig.tight_layout();fig.savefig(OUT/"training_histories.png",dpi=160);plt.close(fig)

    elapsed=time.perf_counter()-started
    (OUT/"runtime.json").write_text(json.dumps({"total_seconds":elapsed,"finished_local":time.strftime("%Y-%m-%d %H:%M:%S"),"hardware":device_info},indent=2))
    print(f"\nExact Heston premium q={q:.10f}; test paths={len(Z)}; grid OOG={grid.last_out_of_grid_count}; runtime={elapsed:.1f}s")
    print("strategy | mean P&L (SE) | std | MSE | CVaR95 loss | CVaR99 loss | turnover")
    for name,row in rows.items():print(f"{name} | {row['mean_pnl']:.6f} ({row['mean_pnl_se']:.6f}) | {row['std_pnl']:.6f} | {row['mse']:.6f} | {row['cvar95_loss']:.6f} | {row['cvar99_loss']:.6f} | {row['mean_total_turnover']:.4f}")
    print("paired:")
    for item in comparisons:print(item)
    print("direct greek:",json.dumps({k:v for k,v in direct_result.items() if k!="subset_ids"},indent=2))
    print(f"artifacts: {OUT}")


if __name__ == "__main__": main()
