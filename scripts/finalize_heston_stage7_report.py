"""Add paired comparisons and a readable report from saved Stage 7 outputs.

This postprocessor does not retrain models, resimulate paths or change
checkpoint selection; paired statistics use the saved common test P&L arrays.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"/"heston_stage7_cost_pilot"

def paired(a,b,label,eps):
    d=np.asarray(a)-np.asarray(b);se=d.std(ddof=1)/np.sqrt(d.size)
    return {"epsilon":eps,"comparison":label,"mean_difference":float(d.mean()),"se":float(se),"ci95":[float(d.mean()-1.96*se),float(d.mean()+1.96*se)],"std_difference":float(d.std(ddof=1))}

def main():
    m=json.loads((OUT/"test_metrics.json").read_text())
    with np.load(OUT/"test_pathwise_results.npz") as z:
        arrays={k:z[k].copy() for k in z.files if k.startswith("net_")}
    seen={(p["epsilon"],p["comparison"]) for p in m["paired_comparisons"]}
    for eps in m["cost_rates"]:
        key=f"net_eps_{eps}"
        plain=f"plain_eps_{eps:g}";reg=f"regularized_eps_{eps:g}";control="plain_eps_0"
        rows=[(reg,"B_heston_delta","regularized cost-aware minus Heston Delta"),(reg,plain,"regularized minus unregularized cost-aware")]
        if eps>0:rows += [(reg,control,"regularized cost-aware minus zero-cost-trained policy under same evaluation costs")]
        for a,b,label in rows:
            if (eps,label) not in seen:
                m["paired_comparisons"].append(paired(arrays[f"{key}_{a}"],arrays[f"{key}_{b}"],label,eps))
    (OUT/"test_metrics.json").write_text(json.dumps(m,indent=2))
    metrics=m["scenario_metrics"]
    # Separate figure for the second requested tail level, with the same
    # validation-frozen policy for each observed evaluation cost.
    eps=m["cost_rates"];fig,ax=plt.subplots(figsize=(8,4))
    labels=["A_no_hedge","B_heston_delta","plain_eps_0"]
    for label in labels:
        y=[metrics[str(e)][label]["net_cvar99_loss"] for e in eps]
        ax.plot(np.asarray(eps)*100,y,marker="o",label=label)
    for e in eps[1:]:
        for reg in (False,True):
            name=f"{'regularized' if reg else 'plain'}_eps_{e:g}"
            y=[metrics[str(x)][name]["net_cvar99_loss"] if name in metrics[str(x)] else np.nan for x in eps]
            ax.plot(np.asarray(eps)*100,y,marker="o",label=name)
    ax.set(xlabel="Transaction cost rate (%)",ylabel="Net-loss CVaR 99%",title="CVaR 99% by transaction cost");ax.legend(fontsize=6,ncol=2);fig.tight_layout();fig.savefig(OUT/"cvar99_vs_cost.png",dpi=160);plt.close(fig)
    lines=["# Stage 7 controlled transaction-cost pilot","","## Method","",f"Train/validation/test paths: 2,000 / 1,000 / 2,000, with independent streams and common paths. Exact initial premium: {m['exact_initial_price']:.10f}. Thirty trading dates, Heston substeps inherited from the pilot config, zero rates, no maturity liquidation. Epsilon is a fractional rate (for example, 0.001 = 0.10%). Entry trading from zero holdings is charged at t0. Training MSE uses net P&L, with costs included once. The fixed piecewise Greek grid was built from training states; model selection used validation only. The test pool was generated once after all checkpoints were selected.","","Models use LayerNorm, output scale [1,25], recurrence scale [1,25], MSE, and the Stage 5 schedule (100 iterations, batch 256, lr 0.005, validation every 10). Unregularized and turnover-regularized models were initialized with the same seed and trained separately for each epsilon. D uses turnover coefficient 0.05; position regularization is disabled.",""]
    for e in eps:
        lines += [f"## Evaluation epsilon = {e:g} ({e*100:g}%)","","| Strategy | Gross mean | Cost mean | Net mean (SE) | Net std | Net MSE / RMSE | CVaR95 / CVaR99 | Turnover stock / variance / total | Stock abs P50 / P95 / max | Variance abs P50 / P95 / max |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name,r in metrics[str(e)].items():
            lines.append(f"| {name} | {r['mean_gross_pnl']:.5f} | {r['mean_transaction_cost']:.5f} | {r['mean_net_pnl']:.5f} ({r['mean_net_pnl_se']:.5f}) | {r['std_net_pnl']:.5f} | {r['net_mse']:.5f} / {r['net_rmse']:.5f} | {r['net_cvar95_loss']:.5f} / {r['net_cvar99_loss']:.5f} | {r['mean_stock_turnover']:.3f} / {r['mean_variance_swap_turnover']:.3f} / {r['mean_total_turnover']:.3f} | {r['stock_abs_p50']:.4g} / {r['stock_abs_p95']:.4g} / {r['stock_abs_max']:.4g} | {r['variance_swap_abs_p50']:.4g} / {r['variance_swap_abs_p95']:.4g} / {r['variance_swap_abs_max']:.4g} |")
    lines += ["","## Paired comparisons","","Differences are first strategy minus second strategy on the same test paths.","","| Epsilon | Comparison | Mean difference | SE | 95% CI |","|---:|---|---:|---:|---:|"]
    for p in m["paired_comparisons"]:lines.append(f"| {p['epsilon']:g} | {p['comparison']} | {p['mean_difference']:.5f} | {p['se']:.5f} | [{p['ci95'][0]:.5f}, {p['ci95'][1]:.5f}] |")
    hist=json.loads((OUT/"training_histories.json").read_text())
    validation=json.loads((OUT/"validation_metrics.json").read_text())
    selected=json.loads((OUT/"selection_frozen.json").read_text())["models"]
    lines += ["","## Training and validation results","","| Model | Epsilon | Turnover penalty | Selected iteration | Final train objective | Best validation objective | Validation net MSE | Validation mean cost |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,h in hist.items():
        e=selected[name]["epsilon"];idx=max(0,int(selected[name]["selected_iteration"])-1);v=validation[name]
        lines.append(f"| {name} | {e:g} | {selected[name]['regularization']:g} | {selected[name]['selected_iteration']} | {h['train_loss'][idx]:.5f} | {selected[name]['best_validation_objective']:.5f} | {v['net_mse']:.5f} | {v['mean_transaction_cost']:.5f} |")
    lines += ["","Per-run per-iteration train objectives and full-pool validation histories are in `training_histories.json`; checkpoints and run configs are stored in `checkpoints/` and `training_runs/`. Every model selected its final evaluated iteration (100), so convergence beyond the pilot budget is not established.","","## Observations and limitations","","The frictionless Heston Delta hedge has the lowest zero-cost net MSE. Its frictionless variance-swap positions produce substantial turnover and costs as epsilon rises. At epsilon 0.10% and 0.25%, the cost-aware policies reduce mean costs versus the zero-cost-trained control; at 0.01% and 0.05%, they do not. Cost-aware policies still have materially higher net MSE/CVaR than Heston Delta in this pilot. The turnover regularizer lowers turnover across the tested cost settings, but net MSE and CVaR are slightly worse than for the unregularized cost-aware policy at the positive cost levels. These estimates use 2,000 test paths and do not establish statistically robust superiority. Four test states were outside grid bounds and used the explicit warned direct-Greek fallback.","","P&L mean confidence intervals and full pathwise decompositions are in `test_metrics.json` and `test_pathwise_results.npz`. The zero-cost control is evaluated at each positive epsilon without changing its positions. Costs remain proportional rates and no terminal liquidation fee is included.","","## Figures","","- `net_mse_vs_cost.png`","- `mean_cost_vs_cost.png`","- `turnover_vs_cost.png`","- `cvar_vs_cost.png` and `cvar99_vs_cost.png`","- `gross_cost_net.png`","- `holding_distributions.png`","","No Stage 6 files were modified; no experiment above pilot scale was run.",""]
    (OUT/"report.md").write_text("\n".join(lines))
    print(f"Updated paired comparisons and report under {OUT}")

if __name__=="__main__":main()
