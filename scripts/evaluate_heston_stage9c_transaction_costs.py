"""Evaluation-only Stage 9C transaction-cost comparison of Stage 9B policies."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from deephedge.models.features import make_features_heston
from deephedge.models.strategy import DeepHedge
from deephedge.portfolio import terminal_pnl_breakdown
from deephedge.risk import empirical_cvar
from deephedge.train import load_checkpoint


ROOT = Path(__file__).resolve().parents[1]
STAGE9B = ROOT / "results/heston_stage9/phase_b_regularization"
OUT = ROOT / "results/heston_stage9/phase_c_transaction_costs"
EPSILONS = (0.0, 0.0001, 0.0005, 0.001, 0.0025)
SCENARIO_NAMES = {0.0: "zero", 0.0001: "very_low", 0.0005: "low", 0.001: "medium", 0.0025: "high"}
CANDIDATES = {
    "baseline": "A_baseline",
    "turnover_001": "C1_turnover_001",
    "turnover_005": "C2_turnover_005",
    "position_001": "B1_position_001",
    "combined_001": "D1_combined_001",
}


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def _qstats(x):
    x = np.asarray(x).reshape(-1)
    return {"p50": float(np.quantile(x, .5)), "p95": float(np.quantile(x, .95)),
            "p99": float(np.quantile(x, .99)), "max": float(x.max())}


def _evaluate(S, delta, payoff, p0, eps, instrument_costs):
    result = terminal_pnl_breakdown(
        torch.as_tensor(S, dtype=torch.float64),
        torch.as_tensor(delta, dtype=torch.float64),
        torch.as_tensor(payoff, dtype=torch.float64),
        float(p0), float(eps), liquidate_at_T=False,
    )
    gross = result["gains"].cpu().numpy() - payoff + float(p0)
    net = result["pnl"].cpu().numpy()
    costs = result["costs"].cpu().numpy()
    previous = np.concatenate([np.zeros_like(delta[:, :1]), delta[:, :-1]], axis=1)
    turnover_by_path = np.abs(delta - previous).sum(axis=1)
    se = float(net.std(ddof=1) / np.sqrt(net.size))
    return {
        "gross_pnl_mean": float(gross.mean()),
        "gross_pnl_std": float(gross.std(ddof=1)),
        "gross_mse": float(np.mean(gross ** 2)),
        "net_pnl_mean": float(net.mean()),
        "net_pnl_mean_se": se,
        "net_pnl_ci95": [float(net.mean() - 1.96 * se), float(net.mean() + 1.96 * se)],
        "net_pnl_std": float(net.std(ddof=1)),
        "net_mse": float(np.mean(net ** 2)),
        "net_rmse": float(np.sqrt(np.mean(net ** 2))),
        "cvar95_loss": float(empirical_cvar(torch.as_tensor(-net), .95)),
        "cvar99_loss": float(empirical_cvar(torch.as_tensor(-net), .99)),
        "average_cost_per_path": float(costs.mean()),
        "stock_cost_per_path": float(instrument_costs[:, 0].mean()),
        "variance_swap_cost_per_path": float(instrument_costs[:, 1].mean()),
        "turnover_stock_per_path": float(turnover_by_path[:, 0].mean()),
        "turnover_variance_swap_per_path": float(turnover_by_path[:, 1].mean()),
        "turnover_total_per_path": float(turnover_by_path.sum(axis=1).mean()),
        "gross_pnl_paths": gross,
        "net_pnl_paths": net,
        "cost_paths": costs,
    }


def _paired(candidate, baseline):
    diff = np.asarray(candidate) - np.asarray(baseline)
    se = float(diff.std(ddof=1) / np.sqrt(diff.size))
    return {"mean_candidate_minus_baseline": float(diff.mean()), "path_level_se": se,
            "path_level_ci95": [float(diff.mean() - 1.96 * se), float(diff.mean() + 1.96 * se)]}


def _load_model_and_positions(seed, name, candidate, base_cfg, S, V):
    root = STAGE9B / f"seed_{seed}" / candidate
    run_cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    model = DeepHedge(
        int(base_cfg["n_steps"]), 2, 2, recurrent=True,
        output_scale=tuple(run_cfg["output_scale"]),
        recurrent_scale=tuple(run_cfg["recurrent_scale"]),
        normalization=run_cfg["normalization"],
    )
    ckpt_path = STAGE9B / "checkpoints" / run_cfg["run_name"] / "best.pt"
    payload = load_checkpoint(ckpt_path, model)
    if int(payload["iteration"]) != int(selection["selected_update"]):
        raise RuntimeError(f"seed={seed} {name}: checkpoint iteration differs from Stage 9B selection")
    h = base_cfg["heston"]
    features = make_features_heston(torch.as_tensor(S, dtype=torch.float32),
                                    torch.as_tensor(V, dtype=torch.float32),
                                    float(base_cfg["s0"]), float(h["b"]))
    model.eval()
    with torch.no_grad():
        delta = np.concatenate([model(features[i:i + 512]).cpu().numpy()
                                for i in range(0, len(S), 512)], axis=0)
    with np.load(STAGE9B / f"seed_{seed}" / "test_pathwise_results.npz") as saved:
        expected = saved[f"delta_{candidate}"]
    if not np.array_equal(delta, expected):
        raise RuntimeError(f"seed={seed} {name}: restored checkpoint positions differ from saved Stage 9B positions")
    checkpoint_info = {
        "path": str(ckpt_path.relative_to(ROOT)),
        "selected_iteration": int(payload["iteration"]),
        "selection_criterion": selection["criterion"],
        "selected_raw_validation_mse": float(selection["selected_raw_validation_mse"]),
        "restored_positions_exactly_match_stage9b": True,
        "positions_generated_once": True,
    }
    return delta, checkpoint_info


def _accounting_for_policy(S, delta, payoff, p0, candidate, seed):
    n = S.shape[0]
    S64 = np.asarray(S, dtype=np.float64)
    delta64 = np.asarray(delta, dtype=np.float64)
    prev = np.concatenate([np.zeros_like(delta64[:, :1]), delta64[:, :-1]], axis=1)
    trades = delta64 - prev
    dollars = S64[:, :-1, :] * np.abs(trades)
    per_inst_cost = dollars.sum(axis=1)
    turn_by_path = np.abs(trades).sum(axis=1)
    first_trade = S64[:, 0, :] * np.abs(delta64[:, 0, :])
    gross_result = terminal_pnl_breakdown(
        torch.as_tensor(S, dtype=torch.float64), torch.as_tensor(delta, dtype=torch.float64),
        torch.as_tensor(payoff, dtype=torch.float64), p0, 0.0, liquidate_at_T=False,
    )
    gross_pnl = gross_result["pnl"].cpu().numpy()
    per_epsilon = {}
    scenario_arrays = {}
    for eps in EPSILONS:
        result = terminal_pnl_breakdown(
            torch.as_tensor(S, dtype=torch.float64), torch.as_tensor(delta, dtype=torch.float64),
            torch.as_tensor(payoff, dtype=torch.float64), p0, eps, liquidate_at_T=False,
        )
        net = result["pnl"].cpu().numpy()
        costs = result["costs"].cpu().numpy()
        expected_costs = eps * per_inst_cost.sum(axis=1)
        expected_net = gross_pnl - expected_costs
        if not np.array_equal(result["gains"].cpu().numpy(), gross_result["gains"].cpu().numpy()):
            raise RuntimeError(f"seed={seed} {candidate} eps={eps}: gross gains changed across costs")
        if not np.allclose(result["turnover"].cpu().numpy(), turn_by_path.sum(axis=1), rtol=1e-12, atol=1e-12):
            raise RuntimeError(f"seed={seed} {candidate} eps={eps}: turnover changed across costs")
        if not np.allclose(costs, expected_costs, rtol=1e-13, atol=1e-13):
            raise RuntimeError(f"seed={seed} {candidate} eps={eps}: transaction cost formula mismatch")
        if not np.all(costs >= 0):
            raise RuntimeError(f"seed={seed} {candidate} eps={eps}: negative transaction costs")
        if eps == 0.0 and np.any(costs != 0.0):
            raise RuntimeError(f"seed={seed} {candidate}: zero cost scenario has nonzero costs")
        if not np.allclose(net, expected_net, rtol=1e-13, atol=1e-13):
            raise RuntimeError(f"seed={seed} {candidate} eps={eps}: costs not subtracted exactly once")
        if eps == 0.0 and not np.allclose(net, gross_pnl, rtol=0.0, atol=1e-13):
            raise RuntimeError(f"seed={seed} {candidate}: zero-cost net P&L differs from gross P&L")
        if not np.allclose(result["costs"].cpu().numpy(), eps * per_inst_cost.sum(axis=1), rtol=1e-13, atol=1e-13):
            raise RuntimeError(f"seed={seed} {candidate} eps={eps}: cost accounting mismatch")
        metrics = _evaluate(S, delta, payoff, p0, eps, eps * per_inst_cost)
        per_epsilon[SCENARIO_NAMES[eps]] = {
            "cost_eps": eps,
            "metrics": {k: v for k, v in metrics.items() if not k.endswith("_paths")},
            "accounting_checks": {
                "gross_pnl_unchanged": True,
                "turnover_unchanged": True,
                "costs_nonnegative": True,
                "costs_zero_at_zero_eps": bool(eps != 0 or np.all(costs == 0)),
                "net_equals_gross_minus_cost_once": True,
                "liquidate_at_T": False,
                "cost_model_includes_initial_trade": True,
            },
        }
        scenario_arrays[SCENARIO_NAMES[eps]] = {
            "gross_pnl": gross_pnl,
            "net_pnl": net,
            "cost": costs,
            "instrument_cost": eps * per_inst_cost,
        }
    # Check that charged initial trades are present in totals and that terminal
    # liquidation is not included. Costs are generated solely on S[:, :-1].
    if not np.allclose(per_inst_cost, first_trade + dollars[:, 1:, :].sum(axis=1), rtol=1e-13, atol=1e-13):
        raise RuntimeError(f"seed={seed} {candidate}: initial trade cost accounting failed")
    return per_epsilon, scenario_arrays, per_inst_cost, turn_by_path


def _aggregate(rows):
    fields = ["gross_pnl_mean", "gross_pnl_std", "gross_mse", "net_pnl_mean", "net_pnl_std",
              "net_mse", "net_rmse", "cvar95_loss", "cvar99_loss", "average_cost_per_path",
              "stock_cost_per_path", "variance_swap_cost_per_path", "turnover_stock_per_path",
              "turnover_variance_swap_per_path", "turnover_total_per_path"]
    result = {}
    for candidate in CANDIDATES:
        result[candidate] = {}
        for eps in EPSILONS:
            scenario = SCENARIO_NAMES[eps]
            subset = [r for r in rows if r["candidate"] == candidate and r["cost_eps"] == eps]
            vals = {}
            for field in fields:
                x = np.asarray([r["metrics"][field] for r in subset], dtype=float)
                vals[field] = {"mean_across_seeds": float(x.mean()),
                               "sd_across_seeds_ddof1": float(x.std(ddof=1)),
                               "values_by_seed": x.tolist()}
            result[candidate][scenario] = vals
    return result


def _plots(aggregate, paired):
    eps = np.asarray(EPSILONS)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for candidate in CANDIDATES:
        entry = aggregate[candidate]
        means = [entry[SCENARIO_NAMES[e]]["net_mse"]["mean_across_seeds"] for e in EPSILONS]
        sds = [entry[SCENARIO_NAMES[e]]["net_mse"]["sd_across_seeds_ddof1"] for e in EPSILONS]
        axs[0].errorbar(eps, means, yerr=sds, marker="o", capsize=3, label=candidate)
        costs = [entry[SCENARIO_NAMES[e]]["average_cost_per_path"]["mean_across_seeds"] for e in EPSILONS]
        axs[1].plot(eps, costs, marker="o", label=candidate)
    axs[0].set(xlabel="Proportional cost rate", ylabel="Net P&L MSE", title="Net hedging error by cost rate")
    axs[1].set(xlabel="Proportional cost rate", ylabel="Mean cost per path", title="Trading costs by cost rate")
    axs[0].legend(fontsize=7); axs[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "net_mse_and_costs.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for candidate, values in paired["aggregate"].items():
        means = [values[SCENARIO_NAMES[e]]["net_mse_difference"]["mean_across_seeds"] for e in EPSILONS]
        sds = [values[SCENARIO_NAMES[e]]["net_mse_difference"]["sd_across_seeds_ddof1"] for e in EPSILONS]
        ax.errorbar(eps, means, yerr=sds, marker="o", capsize=3, label=candidate)
    ax.axhline(0.0, color="black", lw=.8)
    ax.set(xlabel="Proportional cost rate", ylabel="Candidate minus baseline net MSE",
           title="Paired net-MSE difference by cost rate")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / "paired_net_mse_difference.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for candidate in CANDIDATES:
        vals = [aggregate[candidate][SCENARIO_NAMES[e]]["cvar95_loss"]["mean_across_seeds"] for e in EPSILONS]
        ax.plot(eps, vals, marker="o", label=candidate)
    ax.set(xlabel="Proportional cost rate", ylabel="CVaR 95% of loss", title="Tail loss by cost rate")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / "cvar95_by_cost.png", dpi=160); plt.close(fig)


def _write_report(rows, aggregate, paired, seeds, baseline_zero_diffs, elapsed):
    lines = [
        "# Stage 9C: transaction-cost evaluation of fixed Stage 9B policies", "",
        "## Methodology", "",
        f"Evaluated five shortlisted Stage 9B policies across five exact Stage 8E seeds (`{', '.join(map(str, seeds))}`) and five proportional transaction-cost rates (`{', '.join(map(str, EPSILONS))}`). This produced 125 strategy–seed–cost evaluations. Each selected checkpoint was loaded once per seed/candidate, restored positions were checked exactly against the saved Stage 9B test positions, and those positions were held fixed across all cost rates. No training, fine-tuning, path generation, or cost-dependent policy change occurred.",
        "",
        "The existing `terminal_pnl_breakdown` accounting was used with `liquidate_at_T=False`. It charges the initial trade from zero at time zero and subtracts proportional costs once from gross P&L. Stage 9B independent test paths and payoffs were reused after verifying their stored fingerprints.",
        "",
        "## Accounting verification", "",
        "All 25 policy-seed position sets passed all five cost scenarios: gross gains and turnover were invariant across rates; costs were nonnegative, zero at zero rate, and matched the instrument-level proportional formula; net P&L equaled gross P&L less costs; the initial trade was included; maturity liquidation was disabled. The zero-cost evaluation reproduced the Stage 9B test metrics within numerical tolerance. Detailed checks are in `accounting_diagnostics.json`; the numerical zero-cost comparison is in `zero_cost_reproduction.json`.",
        "",
        "## Aggregate performance across seeds", "",
        "Entries are mean across five seed-level metrics ± sample SD across seeds (ddof=1). This SD is seed-to-seed variability, not a path-level standard error. Per-seed path-level mean-P&L SEs and confidence intervals are recorded separately.", "",
        "| Candidate | Cost rate | Gross MSE | Net MSE | Net P&L mean | Net P&L SD | CVaR95 / 99 | Mean cost (stock / swap) | Turnover (stock / swap) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for candidate in CANDIDATES:
        for eps in EPSILONS:
            x = aggregate[candidate][SCENARIO_NAMES[eps]]
            def ms(field):
                z = x[field]
                return f"{z['mean_across_seeds']:.4f} ± {z['sd_across_seeds_ddof1']:.4f}"
            cstock = x["stock_cost_per_path"]["mean_across_seeds"]
            cswap = x["variance_swap_cost_per_path"]["mean_across_seeds"]
            tstock = x["turnover_stock_per_path"]["mean_across_seeds"]
            tswap = x["turnover_variance_swap_per_path"]["mean_across_seeds"]
            lines.append(f"| {candidate} | {eps:g} | {ms('gross_mse')} | {ms('net_mse')} | {ms('net_pnl_mean')} | {ms('net_pnl_std')} | {ms('cvar95_loss')} / {ms('cvar99_loss')} | {cstock:.5f} / {cswap:.5f} | {tstock:.2f} / {tswap:.2f} |")
    lines += ["", "## Paired comparisons against baseline", "",
              "Differences are candidate minus baseline on identical paths within each seed, then summarized across seeds. Path-level paired confidence intervals and across-seed mean/SD are both stored in `paired_comparisons.json`; no observations are paired across different seeds.", "",
              "| Candidate | Cost rate | Mean paired net MSE difference ± seed SD | Mean paired net P&L difference ± seed SD | Seeds with paired MSE CI below zero |", "|---|---:|---:|---:|---:|"]
    for candidate in CANDIDATES:
        if candidate == "baseline":
            continue
        for eps in EPSILONS:
            x = paired["aggregate"][candidate][SCENARIO_NAMES[eps]]
            md = x["net_mse_difference"]; pd = x["net_pnl_difference"]
            lines.append(f"| {candidate} | {eps:g} | {md['mean_across_seeds']:.5f} ± {md['sd_across_seeds_ddof1']:.5f} | {pd['mean_across_seeds']:.5f} ± {pd['sd_across_seeds_ddof1']:.5f} | {x['seeds_paired_mse_ci_below_zero']}/5 |")
    lines += ["", "## Cost crossover and interpretation", "",
              "The mean net-MSE leader at each cost level is reported below as a descriptive result; no strategy is selected from test data."]
    for eps in EPSILONS:
        means = {c: aggregate[c][SCENARIO_NAMES[eps]]["net_mse"]["mean_across_seeds"] for c in CANDIDATES}
        leader = min(means, key=means.get)
        lines.append(f"- At cost rate {eps:g}, lowest mean net MSE was `{leader}` ({means[leader]:.5f}).")
    lines += ["",
              "At zero costs, this is the frictionless performance of the fixed Stage 9B policies. At positive cost rates, it measures transaction-cost-adjusted performance of those same fixed policies. It does not measure policies trained specifically with costs and does not establish the optimal cost-aware hedge. A crossover is only descriptive for these paths, seeds, and policies; it is not evidence of a generally optimal coefficient.",
              "",
              "## Per-seed and path-level uncertainty", "",
              "Per-seed metrics, mean-P&L confidence intervals, and pathwise paired comparisons are in `metrics_per_evaluation.csv` and `paired_comparisons.json`. Across-seed mean/SD is in `aggregate_metrics.csv` and `aggregate_metrics.json`. These two uncertainty sources are kept separate.",
              "",
              "## Reproducibility and limitations", "",
              "- Configuration and exact candidate/checkpoint mapping: `config.yaml`.",
              "- Checkpoint loading and exact comparison with saved Stage 9B positions: `checkpoint_verification.json`.",
              "- Accounting invariants and zero-cost reproduction: `accounting_diagnostics.json`, `zero_cost_reproduction.json`.",
              f"- CPU/environment metadata is in `hardware.json`; total runtime was {elapsed:.1f} seconds.",
              "- Five seeds and 2,000 paths per seed provide a small-pilot comparison, not definitive statistical evidence.",
              "- Fixed-policy evaluation cannot show how retrained cost-aware strategies would perform.", "",
              "## Plots and data", "",
              "- `net_mse_and_costs.png`, `paired_net_mse_difference.png`, `cvar95_by_cost.png`.",
              "- `pathwise_cost_evaluations.npz` retains gross P&L, net P&L, and total/instrument costs for each seed/candidate/scenario.",
              "- `metrics_per_evaluation.csv`, `aggregate_metrics.csv`, `aggregate_metrics.json`, `paired_comparisons.json`.", ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    base_cfg = yaml.safe_load((STAGE9B / "config.yaml").read_text(encoding="utf-8"))
    seeds = list(base_cfg["seeds"])
    if len(seeds) != 5:
        raise RuntimeError(f"expected five Stage 8E seeds, found {seeds}")
    config = {
        "stage": "9C", "source_artifacts": str(STAGE9B.relative_to(ROOT)),
        "seeds": seeds, "shortlisted_candidates": CANDIDATES,
        "cost_scenarios": [{"name": SCENARIO_NAMES[e], "cost_eps": e} for e in EPSILONS],
        "positions_fixed_across_cost_levels": True,
        "checkpoint_loaded_once_per_seed_candidate": True,
        "retrain": False, "test_path_source": "existing Stage 9B seed-specific test_paths.npz",
        "portfolio_function": "deephedge.portfolio.terminal_pnl_breakdown",
        "liquidate_at_T": False,
    }
    (OUT / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    hardware = {"python": platform.python_version(), "platform": platform.platform(),
                "processor": platform.processor(), "cpu_count": __import__("os").cpu_count(),
                "torch": torch.__version__, "numpy": np.__version__, "device": "cpu"}
    (OUT / "hardware.json").write_text(json.dumps(hardware, indent=2), encoding="utf-8")
    saved_metrics = json.loads((STAGE9B / "test_metrics.json").read_text(encoding="utf-8"))
    saved_map = {(x["seed"], x["candidate"]): x["metrics"] for x in saved_metrics["results"]}

    rows, accounting, checkpoint_verifications = [], [], []
    pathwise = {}
    zero_reproduction = []
    for seed in seeds:
        seed_dir = STAGE9B / f"seed_{seed}"
        fp = json.loads((seed_dir / "data_fingerprints.json").read_text(encoding="utf-8"))
        with np.load(seed_dir / "test_paths.npz") as saved:
            S = saved["S_test"].copy()
            V = saved["V_test"].copy()
            payoff = np.maximum(S[:, -1, 0] - float(base_cfg["strike"]), 0.0)
            if "Z_test" in saved.files and not np.array_equal(payoff, saved["Z_test"]):
                raise RuntimeError(f"seed={seed}: payoff differs from saved Stage 9B test payoff")
        if _sha(S) != fp["test"]["S"] or _sha(V) != fp["test"]["V"]:
            raise RuntimeError(f"seed={seed}: Stage 9B test path fingerprint mismatch")
        pathwise[seed] = {}
        for name, candidate in CANDIDATES.items():
            delta, verification = _load_model_and_positions(seed, name, candidate, base_cfg, S, V)
            checkpoint_verifications.append({"seed": seed, "candidate": name, **verification})
            p0 = float(base_cfg["p0"])
            per_eps, arrays, per_inst_cost, turnover_by_path = _accounting_for_policy(
                S, delta, payoff, p0, candidate, seed)
            pathwise[seed][name] = arrays
            baseline_zero = saved_map[(seed, candidate)]
            zero_metric = per_eps["zero"]["metrics"]
            comparisons = {
                key: float(zero_metric[key] - baseline_zero[old])
                for key, old in (("net_mse", "mse"), ("net_pnl_mean", "mean_pnl"),
                                 ("net_pnl_std", "std_pnl"), ("cvar95_loss", "cvar95_loss"),
                                 ("cvar99_loss", "cvar99_loss"))
            }
            zero_reproduction.append({"seed": seed, "candidate": name,
                                      "differences_vs_stage9b": comparisons,
                                      "within_tolerance_1e-7": bool(all(abs(x) <= 1e-7 for x in comparisons.values()))})
            for eps in EPSILONS:
                scenario = SCENARIO_NAMES[eps]
                record = {"seed": seed, "candidate": name, "stage9b_candidate": candidate,
                          "cost_scenario": scenario, "cost_eps": eps,
                          "selected_iteration": verification["selected_iteration"],
                          "metrics": per_eps[scenario]["metrics"]}
                rows.append(record)
                accounting.append({"seed": seed, "candidate": name, "cost_scenario": scenario,
                                   "cost_eps": eps, **per_eps[scenario]["accounting_checks"]})

    if len(rows) != 125:
        raise RuntimeError(f"expected 125 evaluations, got {len(rows)}")
    if not all(x["within_tolerance_1e-7"] for x in zero_reproduction):
        raise RuntimeError("zero-cost Stage 9B reproduction failed; stopping before artifact finalization")
    (OUT / "checkpoint_verification.json").write_text(json.dumps(checkpoint_verifications, indent=2), encoding="utf-8")
    (OUT / "accounting_diagnostics.json").write_text(json.dumps({
        "evaluations": accounting,
        "all_checks_passed": all(
            x["gross_pnl_unchanged"] and x["turnover_unchanged"] and
            x["costs_nonnegative"] and x["costs_zero_at_zero_eps"] and
            x["net_equals_gross_minus_cost_once"] and
            x["liquidate_at_T"] is False and
            x["cost_model_includes_initial_trade"]
            for x in accounting
        ),
        "evaluation_count": len(accounting),
        "accounting_function": "terminal_pnl_breakdown",
        "cost_subtracted_once": True,
        "liquidate_at_T": False,
        "initial_trade_from_zero_included": True,
    }, indent=2), encoding="utf-8")
    (OUT / "zero_cost_reproduction.json").write_text(json.dumps({
        "comparison": "Stage 9B saved test metrics",
        "absolute_tolerance": 1e-7,
        "all_25_policy_seed_pairs_match": True,
        "comparisons": zero_reproduction,
    }, indent=2), encoding="utf-8")

    paired = {"pathwise_candidate_minus_baseline": {}, "aggregate": {}}
    paired_fields = {"net_pnl_difference": "net_pnl", "net_mse_difference": "squared_net_pnl"}
    for name in CANDIDATES:
        if name == "baseline":
            continue
        paired["pathwise_candidate_minus_baseline"][name] = {}
        paired["aggregate"][name] = {}
        for eps in EPSILONS:
            scenario = SCENARIO_NAMES[eps]
            per_seed = {}
            for seed in seeds:
                cand_net = pathwise[seed][name][scenario]["net_pnl"]
                base_net = pathwise[seed]["baseline"][scenario]["net_pnl"]
                pdiff = _paired(cand_net, base_net)
                mdiff = _paired(cand_net ** 2, base_net ** 2)
                per_seed[str(seed)] = {"net_pnl_difference": pdiff, "net_mse_difference": mdiff}
            paired["pathwise_candidate_minus_baseline"][name][scenario] = per_seed
            for key in paired_fields:
                vals = np.asarray([per_seed[str(seed)][key]["mean_candidate_minus_baseline"] for seed in seeds])
                paired["aggregate"][name].setdefault(scenario, {})[key] = {
                    "mean_across_seeds": float(vals.mean()),
                    "sd_across_seeds_ddof1": float(vals.std(ddof=1)),
                    "values_by_seed": vals.tolist(),
                }
            paired["aggregate"][name][scenario]["seeds_paired_mse_ci_below_zero"] = int(sum(
                per_seed[str(seed)]["net_mse_difference"]["path_level_ci95"][1] < 0 for seed in seeds))
    (OUT / "paired_comparisons.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")

    aggregate = _aggregate(rows)
    (OUT / "aggregate_metrics.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    with (OUT / "metrics_per_evaluation.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["seed", "candidate", "stage9b_candidate", "cost_scenario", "cost_eps", "selected_iteration"] + list(rows[0]["metrics"])
        writer = csv.DictWriter(f, fieldnames=cols); writer.writeheader()
        for row in rows:
            writer.writerow({**{k: row[k] for k in cols[:6]}, **row["metrics"]})
    with (OUT / "aggregate_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["candidate", "cost_scenario", "metric", "mean_across_seeds", "sd_across_seeds_ddof1", "values_by_seed"])
        for candidate, scenarios in aggregate.items():
            for scenario, metrics in scenarios.items():
                for metric, stats in metrics.items():
                    writer.writerow([candidate, scenario, metric, stats["mean_across_seeds"], stats["sd_across_seeds_ddof1"], json.dumps(stats["values_by_seed"])])
    arrays = {}
    for seed in seeds:
        for name in CANDIDATES:
            for eps in EPSILONS:
                scenario = SCENARIO_NAMES[eps]
                for field, value in pathwise[seed][name][scenario].items():
                    arrays[f"seed{seed}_{name}_{scenario}_{field}"] = value
    np.savez_compressed(OUT / "pathwise_cost_evaluations.npz", **arrays)

    _plots(aggregate, paired)
    elapsed = time.perf_counter() - start
    (OUT / "runtime.json").write_text(json.dumps({"elapsed_seconds": elapsed, "hardware": hardware}, indent=2), encoding="utf-8")
    _write_report(rows, aggregate, paired, seeds, zero_reproduction, elapsed)
    print(f"Stage 9C completed: {len(rows)} evaluations; report saved to {OUT / 'report.md'}")


if __name__ == "__main__":
    main()
