"""Finish Stage 6 diagnostics from the already frozen/saved test evaluation.

Does not resimulate or reevaluate the 100k test pool. Computes the requested
direct-Greek comparison on only eight post-selection test paths and creates
plots from saved Stage 6 metrics.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from deephedge.pricing.heston_greeks import heston_greeks
from deephedge.portfolio import terminal_pnl_breakdown

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"/"heston_stage6_final"

def paired(a,b,label):
    d=np.asarray(a)-np.asarray(b);se=d.std(ddof=1)/np.sqrt(d.size)
    return {"comparison":label,"mean_difference":float(d.mean()),"se":float(se),"ci95":[float(d.mean()-1.96*se),float(d.mean()+1.96*se)],"std_difference":float(d.std(ddof=1))}

def main():
    t0=time.perf_counter()
    cfg=__import__("yaml").safe_load((OUT/"config.yaml").read_text());h=cfg["heston"]
    with np.load(OUT/"test_paths.npz") as z:S=z["S"];V=z["V"];Z=z["Z"]
    with np.load(OUT/"pnl_and_holdings.npz") as z:
        pnl={k[4:]:z[k].copy() for k in z.files if k.startswith("pnl_")}
        delta={k[6:]:z[k].copy() for k in z.files if k.startswith("delta_")}
    # Horizon turnover is the pathwise sum over dates, averaged over paths.
    trades={}
    for name,d in delta.items():
        previous=np.concatenate((np.zeros_like(d[:,:1]),d[:,:-1]),axis=1)
        trades[name]=np.abs(d-previous).sum(axis=1).mean(axis=0)
    metrics=json.loads((OUT/"test_metrics.json").read_text());rows=metrics["metrics"]
    for name,row in rows.items():
        row["mean_turnover_by_instrument"]=trades[name].tolist()
        row["mean_total_turnover"]=float(trades[name].sum())
    (OUT/"test_metrics.json").write_text(json.dumps(metrics,indent=2))
    holding_diag=json.loads((OUT/"holding_turnover_diagnostics.json").read_text())
    for name,row in rows.items():
        holding_diag[name]["mean_turnover_by_instrument"]=row["mean_turnover_by_instrument"]
        holding_diag[name]["mean_total_turnover"]=row["mean_total_turnover"]
    (OUT/"holding_turnover_diagnostics.json").write_text(json.dumps(holding_diag,indent=2))
    # Purposefully small due to per-state Fourier cost. Selection is only for
    # post-selection diagnosis and has no effect on model or grid choice.
    n_direct=8; rng=np.random.default_rng(cfg["seed"]+90210)
    meanv=V[:,:-1].mean(axis=1); low=np.argsort(meanv)[:4]
    rand=rng.choice(len(Z),4,replace=False); ids=np.unique(np.r_[low,rand])
    ts=np.broadcast_to(cfg["T"]-np.arange(cfg["n_steps"])*cfg["T"]/cfg["n_steps"],(len(ids),cfg["n_steps"]))
    s=S[ids,:-1,0];v=V[ids,:-1]
    print(f"Direct Fourier Greeks on {len(ids)} paths ({len(ids)*cfg['n_steps']} states)...",flush=True)
    ds,dv=heston_greeks(ts,s,v,cfg["strike"],h["alpha"],h["b"],h["rho"],h["sigma"])
    den=-np.expm1(-h["alpha"]*ts)/h["alpha"]
    direct=np.stack((ds,dv/den),axis=-1);interp=delta["B_heston_delta_piecewise"][ids]
    errs={}
    for j,name in enumerate(("stock_delta","variance_swap_delta")):
        e=np.abs(interp[...,j]-direct[...,j]);ref=np.abs(direct[...,j]);mask=ref>max(float(np.median(ref))*1e-3,1e-8)
        errs[name]={"mean_abs":float(e.mean()),"median_abs":float(np.median(e)),"p95_abs":float(np.quantile(e,.95)),"max_abs":float(e.max()),"relative_median_where_reference_meaningful":float(np.median(e[mask]/ref[mask])) if mask.any() else None,"n_relative":int(mask.sum())}
    def pl(d,ii):
        return terminal_pnl_breakdown(torch.as_tensor(S[ii],dtype=torch.float64),torch.as_tensor(d,dtype=torch.float64),torch.as_tensor(Z[ii],dtype=torch.float64),cfg["p0_exact"],0.)["pnl"].numpy()
    pd=pl(direct,ids);pi=pl(interp,ids);corr=direct-interp
    cg_stock=np.sum(corr[...,0]*(S[ids,1:,0]-S[ids,:-1,0]),axis=1)
    cg_var=np.sum(corr[...,1]*(S[ids,1:,1]-S[ids,:-1,1]),axis=1)
    diagnostic={"n_subset_paths":len(ids),"n_states":int(len(ids)*cfg["n_steps"]),"subset_rule":"four lowest mean-variance test paths plus four seeded random test paths; post-selection diagnostic only","test_path_indices":ids.tolist(),"greek_errors":errs,"direct_pnl_mean":float(pd.mean()),"interpolated_pnl_mean":float(pi.mean()),"direct_vs_interpolated_pnl":paired(pd,pi,"direct minus interpolated"),"direct_pnl_std":float(pd.std(ddof=1)),"interpolated_pnl_std":float(pi.std(ddof=1)),"stock_correction_gain_mean":float(cg_stock.mean()),"stock_correction_gain_std":float(cg_stock.std(ddof=1)),"variance_swap_correction_gain_mean":float(cg_var.mean()),"variance_swap_correction_gain_std":float(cg_var.std(ddof=1)),"total_correction_gain_mean":float((cg_stock+cg_var).mean())}
    (OUT/"direct_greek_diagnostic.json").write_text(json.dumps(diagnostic,indent=2))
    metrics=json.loads((OUT/"test_metrics.json").read_text());rows=metrics["metrics"]
    pooled=np.concatenate(list(pnl.values()));lo,hi=np.quantile(pooled,[.005,.995])
    fig,ax=plt.subplots(figsize=(9,5))
    for name,a in pnl.items():ax.hist(a,bins=100,density=True,histtype="step",lw=1.5,label=name,range=(lo,hi))
    ax.set(xlabel="Terminal P&L",ylabel="Density",title="Stage 6 common-path P&L distributions");ax.legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/"pnl_distributions.png",dpi=160);plt.close(fig)
    names=list(rows);x=np.arange(len(names));w=.34
    fig,ax=plt.subplots(figsize=(8,4));ax.bar(x-w/2,[rows[k]["cvar95_loss"] for k in names],w,label="CVaR 95%");ax.bar(x+w/2,[rows[k]["cvar99_loss"] for k in names],w,label="CVaR 99%");ax.set_xticks(x,[k.replace("_","\n") for k in names],fontsize=7);ax.set_ylabel("Loss CVaR");ax.legend();fig.tight_layout();fig.savefig(OUT/"cvar_comparison.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(9,7),sharex=True)
    for name,d in delta.items():
        axs[0].plot(np.arange(d.shape[1]),np.quantile(np.abs(d[...,0]),.5,axis=0),label=f"{name} P50")
        axs[0].plot(np.arange(d.shape[1]),np.quantile(np.abs(d[...,0]),.95,axis=0),ls="--",label=f"{name} P95")
        axs[1].plot(np.arange(d.shape[1]),np.quantile(np.abs(d[...,1]),.5,axis=0),label=f"{name} P50")
        axs[1].plot(np.arange(d.shape[1]),np.quantile(np.abs(d[...,1]),.95,axis=0),ls="--",label=f"{name} P95")
    axs[0].set_ylabel("|stock holding|");axs[1].set_ylabel("|variance-swap holding|");axs[1].set_xlabel("Trading date k");axs[0].legend(fontsize=6,ncol=2);axs[1].legend(fontsize=6,ncol=2);fig.tight_layout();fig.savefig(OUT/"holding_quantiles.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));stock=[rows[k]["mean_turnover_by_instrument"][0] for k in names];var=[rows[k]["mean_turnover_by_instrument"][1] for k in names];ax.bar(names,stock,label="Stock");ax.bar(names,var,bottom=stock,label="Variance swap");ax.tick_params(axis="x",rotation=30,labelsize=7);ax.set_ylabel("Mean unit turnover");ax.legend();fig.tight_layout();fig.savefig(OUT/"turnover_comparison.png",dpi=160);plt.close(fig)
    comparisons=metrics["paired_comparisons"];fig,ax=plt.subplots(figsize=(8,4));means=[c["mean_difference"] for c in comparisons];lower=[m-c["ci95"][0] for m,c in zip(means,comparisons)];upper=[c["ci95"][1]-m for m,c in zip(means,comparisons)];ax.errorbar(np.arange(len(means)),means,yerr=[lower,upper],fmt="o",capsize=4);ax.axhline(0,color="black",lw=.8);ax.set_xticks(np.arange(len(means)),[c["comparison"] for c in comparisons],rotation=20,ha="right",fontsize=7);ax.set_ylabel("Paired P&L difference (95% CI)");fig.tight_layout();fig.savefig(OUT/"paired_comparisons.png",dpi=160);plt.close(fig)
    hist=json.loads((OUT/"training_histories.json").read_text());fig,ax=plt.subplots(figsize=(8,4))
    for label,histrow in hist.items():ax.plot(histrow["eval_iteration"],histrow["val_objective"],marker="o",label=label)
    ax.set(xlabel="Iteration",ylabel="Validation objective",title="Validation selection history");ax.legend();fig.tight_layout();fig.savefig(OUT/"training_histories.png",dpi=160);plt.close(fig)
    (OUT/"runtime.json").write_text(json.dumps({"main_run_started_local":"2026-11-29 16:16:35","main_metrics_first_saved_local":"2026-11-29 16:22:04","main_run_elapsed_to_saved_test_metrics_seconds_approx":329,"direct_diagnostic_and_report_generation_seconds":time.perf_counter()-t0,"note":"The main run's 100k test evaluation and metrics completed before the initial direct-Greek diagnostic was interrupted. This helper used 8 test paths for the post-selection diagnostic; no test strategy was reevaluated."},indent=2))
    lines=["# Stage 6: Final Heston zero-cost benchmark", "", "## Method", "", "100,000 training paths, 20,000 validation paths and 100,000 independent test paths; 30 trading dates, 16 simulator substeps, left-endpoint variance integral, zero transaction costs, no terminal liquidation. The exact initial call price was {:.10f}. All strategies used the same single simulated test pool. The piecewise Heston Delta grid domain came from training states; both learned checkpoints were selected by validation objective before test simulation. Models C and D used identical training/validation arrays, LayerNorm, recurrence/output scales [1, 25], MSE, Adam lr 0.005, batch 256, 100 iterations, validation every 10 iterations. D used turnover regularization 0.05; position regularization was zero. Both best checkpoints were at iteration 100.".format(metrics["exact_initial_price"]), "", "## Test comparison", "", "| Strategy | Mean P&L (SE) | 95% CI | Std | MSE / RMSE | CVaR95 loss | CVaR99 loss |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name,row in rows.items():
        lines.append(f"| {name} | {row['mean_pnl']:.6f} ({row['mean_pnl_se']:.6f}) | [{row['mean_pnl_ci95'][0]:.6f}, {row['mean_pnl_ci95'][1]:.6f}] | {row['std_pnl']:.6f} | {row['mse']:.6f} / {row['rmse']:.6f} | {row['cvar95_loss']:.6f} | {row['cvar99_loss']:.6f} |")
    lines += ["", "| Strategy | Stock abs P50 / P95 / max | Variance-swap abs P50 / P95 / max | Mean turnover stock / variance swap / total |", "|---|---:|---:|---:|"]
    for name,row in rows.items():
        lines.append(f"| {name} | {row['hold_abs_p50'][0]:.4g} / {row['hold_abs_p95'][0]:.4g} / {row['hold_abs_max'][0]:.4g} | {row['hold_abs_p50'][1]:.4g} / {row['hold_abs_p95'][1]:.4g} / {row['hold_abs_max'][1]:.4g} | {row['mean_turnover_by_instrument'][0]:.4g} / {row['mean_turnover_by_instrument'][1]:.4g} / {row['mean_total_turnover']:.4g} |")
    lines += ["", "## Paired comparisons", "", "| Difference | Mean | SE | 95% CI |", "|---|---:|---:|---:|"]
    for c in metrics["paired_comparisons"]: lines.append(f"| {c['comparison']} | {c['mean_difference']:.6f} | {c['se']:.6f} | [{c['ci95'][0]:.6f}, {c['ci95'][1]:.6f}] |")
    lines += ["", "## Direct-Greek diagnostic", "", f"Post-selection only: {diagnostic['n_subset_paths']} shared test paths ({diagnostic['n_states']} states), with four lowest-average-variance paths plus four seeded random paths. Stock-delta mean/max absolute errors were {errs['stock_delta']['mean_abs']:.6g}/{errs['stock_delta']['max_abs']:.6g}; variance-swap-delta errors were {errs['variance_swap_delta']['mean_abs']:.6g}/{errs['variance_swap_delta']['max_abs']:.6g}. Direct minus interpolated hedge P&L was {diagnostic['direct_vs_interpolated_pnl']['mean_difference']:.6g} (95% CI [{diagnostic['direct_vs_interpolated_pnl']['ci95'][0]:.6g}, {diagnostic['direct_vs_interpolated_pnl']['ci95'][1]:.6g}]). This small diagnostic is not a high-precision estimate. See `direct_greek_diagnostic.json` for instrument-wise correction gains.", "", f"The grid reported {metrics['grid_out_of_grid_count']} test states outside its training-derived bounds; these used the explicit warned direct-Greek fallback, not clipping.", "", "## Training and artifacts", "", "Training and validation histories are in `training_histories.json`; plots are listed below. Config, seed streams, hardware, checkpoints, path fingerprints, full common-path metrics, holdings, turnover and path arrays are saved in this directory. Test metrics were computed once after selection. The test paths were not used to choose interpolation or checkpoints.", "", "## Limitations", "", "The learned models ran for the inherited 100-iteration Stage 5 schedule, and both selected the final evaluation point, so these results do not establish convergence beyond that budget. The direct-Greek diagnostic uses eight paths because distinct-state Fourier calls are expensive. Test mean confidence intervals use the normal Monte Carlo approximation. The P&L histogram is display-cropped to central 99% of the pooled P&L range; saved metrics use all paths.", "", "## Plots", "", "- `pnl_distributions.png`", "- `cvar_comparison.png`", "- `holding_quantiles.png`", "- `turnover_comparison.png`", "- `paired_comparisons.png`", "- `training_histories.png`", ""]
    (OUT/"report.md").write_text("\n".join(lines))
    print(json.dumps(diagnostic,indent=2));print(f"Diagnostic/report generation seconds: {time.perf_counter()-t0:.1f}");print(f"Artifacts: {OUT}")

if __name__=="__main__":main()
