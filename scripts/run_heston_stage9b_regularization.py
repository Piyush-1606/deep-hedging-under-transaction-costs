"""Stage 9B controlled position/turnover regularization experiment."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import time
from itertools import product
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
from deephedge.train import load_checkpoint, train


ROOT = Path(__file__).resolve().parents[1]
PHASE_E = ROOT / "results/heston_stage8_training/phase_e_seed_robustness"
OUT = ROOT / "results/heston_stage9/phase_b_regularization"
CANDIDATES = {
    "A_baseline": (0.0, 0.0),
    "B1_position_001": (0.01, 0.0),
    "B2_position_005": (0.05, 0.0),
    "C1_turnover_001": (0.0, 0.01),
    "C2_turnover_005": (0.0, 0.05),
    "D1_combined_001": (0.01, 0.01),
    "D2_combined_005": (0.05, 0.05),
}


def _hash_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def _model(cfg, seed):
    torch.manual_seed(seed)
    return DeepHedge(
        cfg["n_steps"], 2, 2, recurrent=True,
        output_scale=tuple(cfg["output_scale"]),
        recurrent_scale=tuple(cfg["recurrent_scale"]),
        normalization=cfg["normalization"],
    )


@torch.no_grad()
def _predict(model, features, chunk=512):
    model.eval()
    return np.concatenate([model(features[i:i + chunk]).cpu().numpy()
                           for i in range(0, len(features), chunk)], axis=0)


def _qstats(values):
    x = np.asarray(values).reshape(-1)
    return {"p50": float(np.quantile(x, .5)), "p95": float(np.quantile(x, .95)),
            "p99": float(np.quantile(x, .99)), "max": float(x.max())}


def _metrics(S, delta, Z, p0):
    result = terminal_pnl_breakdown(
        torch.as_tensor(S, dtype=torch.float64),
        torch.as_tensor(delta, dtype=torch.float64),
        torch.as_tensor(Z, dtype=torch.float64), p0, 0.0,
        liquidate_at_T=False,
    )
    pnl = result["pnl"].cpu().numpy()
    se = pnl.std(ddof=1) / np.sqrt(pnl.size)
    abs_delta = np.abs(delta)
    prev = np.concatenate([np.zeros_like(delta[:, :1]), delta[:, :-1]], axis=1)
    trades = np.abs(delta - prev)
    consecutive = np.abs(delta[:, 1:] - delta[:, :-1])
    turnover = trades.sum(axis=1)
    return {
        "n_paths": int(pnl.size), "mse": float(np.mean(pnl ** 2)),
        "rmse": float(np.sqrt(np.mean(pnl ** 2))), "mean_pnl": float(pnl.mean()),
        "mean_pnl_se": float(se),
        "mean_pnl_ci95": [float(pnl.mean() - 1.96 * se), float(pnl.mean() + 1.96 * se)],
        "std_pnl": float(pnl.std(ddof=1)),
        "cvar95_loss": float(empirical_cvar(torch.as_tensor(-pnl), .95)),
        "cvar99_loss": float(empirical_cvar(torch.as_tensor(-pnl), .99)),
        "holding_abs": {"stock": _qstats(abs_delta[:, :, 0]),
                        "variance_swap": _qstats(abs_delta[:, :, 1])},
        "turnover_by_instrument": {"stock": float(turnover[:, 0].mean()),
                                   "variance_swap": float(turnover[:, 1].mean())},
        "total_turnover": float(turnover.sum(axis=1).mean()),
        "consecutive_date_abs_change": {"stock": _qstats(consecutive[:, :, 0]),
                                        "variance_swap": _qstats(consecutive[:, :, 1])},
        "pnl_paths": pnl,
    }


def _prepare_seed(seed, global_cfg):
    source = PHASE_E / f"seed_{seed}"
    target = OUT / f"seed_{seed}"
    target.mkdir(parents=True, exist_ok=True)
    data_file = source / "paths.npz"
    fingerprints = json.loads((source / "data_fingerprints.json").read_text(encoding="utf-8"))
    with np.load(data_file) as data:
        S_train, V_train = data["S_train"].copy(), data["V_train"].copy()
        S_val, V_val = data["S_val"].copy(), data["V_val"].copy()
    if _hash_array(S_train) != fingerprints["train"]["S"] or _hash_array(V_train) != fingerprints["train"]["V"]:
        raise RuntimeError(f"seed {seed}: training pool fingerprint mismatch")
    if _hash_array(S_val) != fingerprints["validation"]["S"] or _hash_array(V_val) != fingerprints["validation"]["V"]:
        raise RuntimeError(f"seed {seed}: validation pool fingerprint mismatch")
    np.savez_compressed(target / "train_validation_paths.npz", S_train=S_train,
                        V_train=V_train, S_val=S_val, V_val=V_val)
    (target / "data_fingerprints.json").write_text(json.dumps({
        "train": fingerprints["train"], "validation": fingerprints["validation"]
    }, indent=2), encoding="utf-8")
    return S_train, V_train, S_val, V_val, source, target, fingerprints


def _run_candidate(seed, candidate, position_reg, turnover_reg, cfg, pools,
                   reference_history=None, reference_batch_hash=None):
    S_train, V_train, S_val, V_val, source, seed_dir, fingerprints = pools
    run_name = f"seed_{seed}_{candidate}"
    candidate_dir = seed_dir / candidate
    candidate_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = {
        **cfg, "run_name": run_name, "seed": seed,
        "position_reg": position_reg, "turnover_reg": turnover_reg,
        "regularization_scale": [1.0, 25.0],
        "checkpoint_selection": "raw_validation_mse",
        "record_batch_sequence_hash": True,
        "results_dir": str(OUT / "training_runs"),
        "checkpoints_dir": str(OUT / "checkpoints"),
        "checkpoint_snapshots_dir": None,
    }
    (candidate_dir / "config.yaml").write_text(yaml.safe_dump(run_cfg, sort_keys=False), encoding="utf-8")
    (candidate_dir / "seeds.json").write_text((source / "seeds.json").read_text(encoding="utf-8"), encoding="utf-8")
    h = cfg["heston"]
    Z_train = np.maximum(S_train[:, -1, 0] - cfg["strike"], 0.0)
    Z_val = np.maximum(S_val[:, -1, 0] - cfg["strike"], 0.0)
    St = torch.as_tensor(S_train, dtype=torch.float32)
    Sv = torch.as_tensor(S_val, dtype=torch.float32)
    Vt = torch.as_tensor(V_train, dtype=torch.float32)
    Vv = torch.as_tensor(V_val, dtype=torch.float32)
    ft = make_features_heston(St, Vt, cfg["s0"], h["b"])
    fv = make_features_heston(Sv, Vv, cfg["s0"], h["b"])
    zt = torch.as_tensor(Z_train, dtype=torch.float32)
    zv = torch.as_tensor(Z_val, dtype=torch.float32)
    model = _model(cfg, seed)
    initial_delta = _predict(model, ft)
    initial_train = _metrics(S_train, initial_delta, Z_train, cfg["p0"])
    best, _, history = train(model, St, ft, zt, Sv, fv, zv, run_cfg)
    if history["eval_iteration"] != list(range(0, 501, 10)):
        raise RuntimeError(f"seed {seed} {candidate}: validation evaluations missing")
    if len(history["val_base_objective"]) != 51 or len(history["val_objective"]) != 51:
        raise RuntimeError(f"seed {seed} {candidate}: raw/regularized validation history incomplete")
    selected_i = int(np.argmin(history["val_base_objective"]))
    selected_update = int(history["eval_iteration"][selected_i])
    ckpt = OUT / "checkpoints" / run_name / "best.pt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    clone = _model(cfg, seed)
    load_checkpoint(ckpt, clone)
    if int(payload["iteration"]) != selected_update:
        raise RuntimeError(f"seed {seed} {candidate}: selected checkpoint iteration mismatch")
    torch.testing.assert_close(_predict(best, fv), _predict(clone, fv), rtol=0, atol=0)
    if any(not torch.equal(x, y) for x, y in zip(best.state_dict().values(), clone.state_dict().values())):
        raise RuntimeError(f"seed {seed} {candidate}: restored model weights differ")

    delta_train = _predict(best, ft)
    delta_val = _predict(best, fv)
    selected_train = _metrics(S_train, delta_train, Z_train, cfg["p0"])
    selected_val = _metrics(S_val, delta_val, Z_val, cfg["p0"])
    last = _model(cfg, seed)
    last_payload = load_checkpoint(OUT / "checkpoints" / run_name / "last.pt", last)
    final_delta = _predict(last, ft)
    final_train = _metrics(S_train, final_delta, Z_train, cfg["p0"])

    regularized_at_selected = float(history["val_objective"][selected_i])
    pos_at_selected = float(history["val_position_penalty"][selected_i])
    turn_at_selected = float(history["val_turnover_penalty"][selected_i])
    optimized = {
        "initial_train_mse": initial_train["mse"],
        "final_train_mse_update_500": final_train["mse"],
        "selected_checkpoint_train_mse": selected_train["mse"],
        "raw_validation_mse_at_selected": float(history["val_base_objective"][selected_i]),
        "best_raw_validation_mse": float(np.min(history["val_base_objective"])),
        "regularized_validation_objective_at_selected": regularized_at_selected,
        "position_penalty_at_selected": pos_at_selected,
        "turnover_penalty_at_selected": turn_at_selected,
        "selected_update": selected_update,
        "training_validation_gap_at_selected": float(history["val_base_objective"][selected_i] - selected_train["mse"]),
        "final_raw_validation_mse": float(history["val_base_objective"][-1]),
        "validation_deterioration_after_selected": bool(history["val_base_objective"][-1] > history["val_base_objective"][selected_i]),
        "validation_deterioration_amount": float(history["val_base_objective"][-1] - history["val_base_objective"][selected_i]),
        "gradient_norm_p50_p95_max": [float(x) for x in np.quantile(history["grad_norm"], [.5, .95, 1.])],
        "gradients_finite": bool(np.isfinite(history["grad_norm"]).all() and np.isfinite(history["grad_max_abs"]).all()),
        "train_losses_finite": bool(np.isfinite(history["train_loss"]).all() and np.isfinite(history["train_base_objective"]).all()),
        "validation_values_finite": bool(np.isfinite(history["val_objective"]).all() and np.isfinite(history["val_base_objective"]).all()),
        "nonfinite_gradient_count": int((~np.isfinite(history["grad_norm"])).sum()),
        "nonfinite_train_loss_count": int((~np.isfinite(history["train_loss"])).sum()),
        "nonfinite_validation_count": int((~np.isfinite(history["val_objective"])).sum() + (~np.isfinite(history["val_base_objective"])).sum()),
        "checkpoint_restore_verified": True,
        "checkpoint_iteration": int(payload["iteration"]),
        "last_checkpoint_iteration": int(last_payload["iteration"]),
        "batch_sequence_sha256": history["batch_sequence_sha256"],
        "selected_validation_holdings": selected_val["holding_abs"],
        "selected_validation_turnover_by_instrument": selected_val["turnover_by_instrument"],
    }
    (candidate_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (candidate_dir / "optimization_diagnostics.json").write_text(json.dumps(optimized, indent=2), encoding="utf-8")
    (candidate_dir / "selection.json").write_text(json.dumps({
        "criterion": "minimum raw full-pool validation MSE",
        "selected_update": selected_update,
        "selected_raw_validation_mse": optimized["raw_validation_mse_at_selected"],
        "selected_regularized_validation_objective": regularized_at_selected,
        "selected_position_penalty": pos_at_selected,
        "selected_turnover_penalty": turn_at_selected,
        "checkpoint_round_trip_outputs_exact": True,
        "test_used_for_selection": False,
    }, indent=2), encoding="utf-8")
    np.savez_compressed(candidate_dir / "selected_holdings.npz",
                        delta_train=delta_train, delta_validation=delta_val)

    if reference_history is not None:
        checks = {}
        for key in ("train_loss", "train_base_objective", "grad_norm", "val_objective", "eval_iteration"):
            checks[key] = bool(np.array_equal(np.asarray(history[key]), np.asarray(reference_history[key])))
        checks["raw_validation_matches_unregularized_validation"] = bool(np.array_equal(
            np.asarray(history["val_base_objective"]), np.asarray(history["val_objective"])))
        checks["batch_sequence_hash_matches_reference"] = (
            reference_batch_hash is not None and
            history["batch_sequence_sha256"] == reference_batch_hash
        )
        checks["all_exact"] = all(checks.values())
        (OUT / "baseline_reproduction_check.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
        if not checks["all_exact"]:
            raise RuntimeError("Stage 9B baseline failed exact Stage 8E history reproduction; stopping before further runs")
    return {"seed": seed, "candidate": candidate, "position_reg": position_reg,
            "turnover_reg": turnover_reg, "history": history,
            "optimized": optimized, "selected_train": selected_train,
            "selected_validation": selected_val, "model": best}


def _paired(a, b):
    diff = np.asarray(a) - np.asarray(b)
    se = diff.std(ddof=1) / np.sqrt(diff.size)
    return {"mean_difference": float(diff.mean()), "se": float(se),
            "ci95": [float(diff.mean() - 1.96 * se), float(diff.mean() + 1.96 * se)]}


def _aggregate(rows):
    fields = {
        "best_raw_validation_mse": lambda r: r["optimized"]["best_raw_validation_mse"],
        "regularized_validation_objective_at_selected": lambda r: r["optimized"]["regularized_validation_objective_at_selected"],
        "selected_position_penalty": lambda r: r["optimized"]["position_penalty_at_selected"],
        "selected_turnover_penalty": lambda r: r["optimized"]["turnover_penalty_at_selected"],
        "initial_train_mse": lambda r: r["optimized"]["initial_train_mse"],
        "final_train_mse_update_500": lambda r: r["optimized"]["final_train_mse_update_500"],
        "selected_train_validation_gap": lambda r: r["optimized"]["training_validation_gap_at_selected"],
        "test_mse": lambda r: r["test"]["mse"],
        "test_rmse": lambda r: r["test"]["rmse"],
        "mean_test_pnl": lambda r: r["test"]["mean_pnl"],
        "mean_test_pnl_pathwise_se": lambda r: r["test"]["mean_pnl_se"],
        "test_pnl_std": lambda r: r["test"]["std_pnl"],
        "test_cvar95_loss": lambda r: r["test"]["cvar95_loss"],
        "test_cvar99_loss": lambda r: r["test"]["cvar99_loss"],
        "stock_holding_abs_p50": lambda r: r["test"]["holding_abs"]["stock"]["p50"],
        "stock_holding_abs_p95": lambda r: r["test"]["holding_abs"]["stock"]["p95"],
        "stock_holding_abs_max": lambda r: r["test"]["holding_abs"]["stock"]["max"],
        "variance_swap_holding_abs_p50": lambda r: r["test"]["holding_abs"]["variance_swap"]["p50"],
        "variance_swap_holding_abs_p95": lambda r: r["test"]["holding_abs"]["variance_swap"]["p95"],
        "variance_swap_holding_abs_max": lambda r: r["test"]["holding_abs"]["variance_swap"]["max"],
        "stock_turnover": lambda r: r["test"]["turnover_by_instrument"]["stock"],
        "variance_swap_turnover": lambda r: r["test"]["turnover_by_instrument"]["variance_swap"],
        "total_turnover": lambda r: r["test"]["total_turnover"],
        "stock_consecutive_change_p95": lambda r: r["test"]["consecutive_date_abs_change"]["stock"]["p95"],
        "stock_consecutive_change_max": lambda r: r["test"]["consecutive_date_abs_change"]["stock"]["max"],
        "variance_swap_consecutive_change_p95": lambda r: r["test"]["consecutive_date_abs_change"]["variance_swap"]["p95"],
        "variance_swap_consecutive_change_max": lambda r: r["test"]["consecutive_date_abs_change"]["variance_swap"]["max"],
        "gradient_norm_p50": lambda r: r["optimized"]["gradient_norm_p50_p95_max"][0],
        "gradient_norm_p95": lambda r: r["optimized"]["gradient_norm_p50_p95_max"][1],
        "gradient_norm_max": lambda r: r["optimized"]["gradient_norm_p50_p95_max"][2],
        "selected_update": lambda r: r["optimized"]["selected_update"],
        "training_validation_gap": lambda r: r["optimized"]["training_validation_gap_at_selected"],
    }
    result = {}
    by_candidate = sorted({r["candidate"] for r in rows})
    for candidate in by_candidate:
        cr = [r for r in rows if r["candidate"] == candidate]
        result[candidate] = {}
        for name, getter in fields.items():
            values = np.asarray([getter(r) for r in cr], dtype=float)
            result[candidate][name] = {"mean": float(values.mean()), "sd_across_seeds": float(values.std(ddof=1)),
                                       "values_by_seed": values.tolist()}
        result[candidate]["validation_deterioration_count"] = int(sum(r["optimized"]["validation_deterioration_after_selected"] for r in cr))
    return result


def _plots(rows):
    candidates = list(CANDIDATES)
    fig, ax = plt.subplots(figsize=(10, 5))
    for seed in sorted({r["seed"] for r in rows}):
        for candidate in candidates:
            r = next(x for x in rows if x["seed"] == seed and x["candidate"] == candidate)
            ax.plot(r["history"]["eval_iteration"], r["history"]["val_base_objective"],
                    alpha=.48, lw=.9, label=f"{seed} {candidate}")
    ax.set(xlabel="Update", ylabel="Raw validation MSE", title="Validation histories by seed and candidate")
    ax.legend(fontsize=5, ncol=3); fig.tight_layout(); fig.savefig(OUT / "validation_mse_histories.png", dpi=160); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for candidate in candidates:
        rr = [r for r in rows if r["candidate"] == candidate]
        axs[0].plot([r["optimized"]["position_penalty_at_selected"] for r in rr],
                    [r["optimized"]["raw_validation_mse_at_selected"] for r in rr], "o", label=candidate)
        axs[1].plot([r["optimized"]["turnover_penalty_at_selected"] for r in rr],
                    [r["optimized"]["raw_validation_mse_at_selected"] for r in rr], "o", label=candidate)
    axs[0].set(xlabel="Position penalty at selected checkpoint", ylabel="Raw validation MSE", title="Validation MSE vs position penalty")
    axs[1].set(xlabel="Turnover penalty at selected checkpoint", ylabel="Raw validation MSE", title="Validation MSE vs turnover penalty")
    axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / "validation_regularization_tradeoffs.png", dpi=160); plt.close(fig)

    # Common test paths within each seed; these distributions are descriptive,
    # not pooled as if the five independent seeds were paired observations.
    payload = json.loads((OUT / "test_metrics.json").read_text(encoding="utf-8"))
    all_pnl = []
    for seed in payload["seeds"]:
        with np.load(OUT / f"seed_{seed}" / "test_pathwise_results.npz") as z:
            for candidate in candidates:
                all_pnl.extend(z[f"pnl_{candidate}"].tolist())
    bins = np.histogram_bin_edges(np.asarray(all_pnl), bins=60)
    fig, ax = plt.subplots(figsize=(10, 5))
    for candidate in candidates:
        vals = []
        for seed in payload["seeds"]:
            with np.load(OUT / f"seed_{seed}" / "test_pathwise_results.npz") as z:
                vals.extend(z[f"pnl_{candidate}"].tolist())
        ax.hist(vals, bins=bins, density=True, histtype="step", lw=1.2, label=candidate)
    ax.set(xlabel="Terminal P&L", ylabel="Density", title="Test P&L distributions (within-seed common paths)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / "test_pnl_distributions.png", dpi=160); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for candidate in candidates:
        rr = [r for r in rows if r["candidate"] == candidate]
        axs[0].scatter([r["test"]["mse"] for r in rr], [r["test"]["holding_abs"]["variance_swap"]["p95"] for r in rr], label=candidate)
        axs[1].scatter([r["test"]["mse"] for r in rr], [r["test"]["turnover_by_instrument"]["variance_swap"] for r in rr], label=candidate)
        axs[2].scatter([r["test"]["mse"] for r in rr], [r["test"]["cvar95_loss"] for r in rr], label=candidate)
    axs[0].set(xlabel="Test MSE", ylabel="Swap |holding| P95", title="Error vs position size")
    axs[1].set(xlabel="Test MSE", ylabel="Swap turnover", title="Error vs swap turnover")
    axs[2].set(xlabel="Test MSE", ylabel="CVaR 95% loss", title="Error vs tail risk")
    axs[2].legend(fontsize=6); fig.tight_layout(); fig.savefig(OUT / "test_pareto_comparisons.png", dpi=160); plt.close(fig)


def _write_report(rows, aggregate, seeds, cfg, elapsed, baseline_check):
    lines = [
        "# Stage 9B: controlled position and turnover regularization", "",
        "## Methodology", "",
        f"Ran the seven predeclared candidates on all five Stage 8E seeds: `{', '.join(map(str, seeds))}` (35 runs total). For each seed, Stage 8E's saved, fingerprint-verified train/validation/test pools were reused; this preserves the seed-specific independent streams and the 314159 reference data. Candidates within a seed shared the same train and validation arrays, model initialization seed, and minibatch index sequence. The model, optimizer, learning rate, path counts, dates, Heston simulator settings, payoff, exact premium, and zero-cost accounting were unchanged.",
        "",
        "Every run used raw full-pool validation MSE for checkpoint selection. The raw MSE, regularized validation objective, and both unweighted penalty terms were recorded at update 0 and every 10 updates. Candidate checkpoints were all frozen before test pools were opened. Test comparisons use the same paths within each seed; paths from different seeds are not paired.",
        "",
        "## Baseline reproduction gate", "",
        f"The unregularized 314159 candidate was checked against Stage 8E before the remaining runs proceeded: `{json.dumps(baseline_check, sort_keys=True)}`. The 314159 test pool is therefore the existing independent reference pool; all other seed test pools remain their own independent streams.",
        "",
        "## Per-seed results", "",
        "| Seed | Candidate | Position/turnover λ | Selected update | Train MSE at selected | Best raw val MSE | Regularized val objective | Position / turnover penalty | Train–validation gap | Final-val deterioration? | Test MSE | Mean P&L (SE), 95% CI | P&L SD | CVaR95 / 99 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        o, t = r["optimized"], r["test"]
        lines.append(f"| {r['seed']} | {r['candidate']} | {r['position_reg']:.2g} / {r['turnover_reg']:.2g} | {o['selected_update']} | {o['selected_checkpoint_train_mse']:.5f} | {o['best_raw_validation_mse']:.5f} | {o['regularized_validation_objective_at_selected']:.5f} | {o['position_penalty_at_selected']:.5f} / {o['turnover_penalty_at_selected']:.5f} | {o['training_validation_gap_at_selected']:.5f} | {'yes' if o['validation_deterioration_after_selected'] else 'no'} | {t['mse']:.5f} | {t['mean_pnl']:.5f} ({t['mean_pnl_se']:.5f}), [{t['mean_pnl_ci95'][0]:.5f}, {t['mean_pnl_ci95'][1]:.5f}] | {t['std_pnl']:.5f} | {t['cvar95_loss']:.5f} / {t['cvar99_loss']:.5f} |")
    lines += ["", "## Per-seed position and turnover diagnostics", "",
              "Holding quantiles are absolute units over all paths and trading dates. Turnover sums absolute trades over the horizon, including the initial trade from zero.", "",
              "| Seed | Candidate | Stock abs P50/P95/max | Swap abs P50/P95/max | Turnover stock / swap / total | Consecutive-date change P95 stock / swap |",
              "|---:|---|---:|---:|---:|---:|"]
    for r in rows:
        t = r["test"]; h = t["holding_abs"]; q = t["turnover_by_instrument"]; c = t["consecutive_date_abs_change"]
        lines.append(f"| {r['seed']} | {r['candidate']} | {h['stock']['p50']:.3f}/{h['stock']['p95']:.3f}/{h['stock']['max']:.3f} | {h['variance_swap']['p50']:.2f}/{h['variance_swap']['p95']:.2f}/{h['variance_swap']['max']:.2f} | {q['stock']:.2f} / {q['variance_swap']:.2f} / {t['total_turnover']:.2f} | {c['stock']['p95']:.3f} / {c['variance_swap']['p95']:.2f} |")
    lines += ["", "## Across-seed summaries", "",
              "Mean and sample SD (ddof=1) are across five seed-level estimates. They are not path-level standard errors.", "",
              "| Candidate | Test MSE mean ± seed SD | P&L SD mean ± seed SD | CVaR95 mean ± seed SD | CVaR99 mean ± seed SD | Swap holding P50/P95/max (means) | Swap turnover mean ± seed SD | Selected update mean ± seed SD | Deterioration count |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for candidate, a in aggregate.items():
        def ms(key):
            x = a[key]; return f"{x['mean']:.4f} ± {x['sd_across_seeds']:.4f}"
        h50 = a["variance_swap_holding_abs_p50"]["mean"]
        h95 = a["variance_swap_holding_abs_p95"]["mean"]
        hm = a["variance_swap_holding_abs_max"]["mean"]
        lines.append(f"| {candidate} | {ms('test_mse')} | {ms('test_pnl_std')} | {ms('test_cvar95_loss')} | {ms('test_cvar99_loss')} | {h50:.2f}/{h95:.2f}/{hm:.2f} | {ms('variance_swap_turnover')} | {ms('selected_update')} | {a['validation_deterioration_count']}/5 |")
    lines += ["", "Additional across-seed averages (mean ± sample SD for each numeric column) are available for raw validation MSE, regularized validation objective, penalty terms, train/validation gap, mean test P&L and its path SE, stock holdings/turnover, total turnover, consecutive-date changes, and gradient norms in `aggregate_metrics.csv` and `aggregate_metrics.json`.", ""]
    lines += ["", "## Paired test comparisons against baseline", "",
              "Each candidate-minus-baseline P&L and squared-P&L difference is computed pathwise within the same seed. The per-seed path-level SE/CIs and across-seed summaries are in `paired_comparisons.json`.", "",
              "| Candidate | Mean paired P&L difference across seed means | SD across seed means | Mean paired MSE difference across seed means | Seeds with P&L CI excluding zero |", "|---|---:|---:|---:|---:|"]
    paired = json.loads((OUT / "paired_comparisons.json").read_text(encoding="utf-8"))
    for candidate, info in paired["aggregate"].items():
        lines.append(f"| {candidate} | {info['mean_across_seed_mean_differences']:.5f} | {info['sd_across_seed_mean_differences']:.5f} | {info['mean_paired_mse_difference_across_seed_means']:.5f} | {info['seed_ci_excludes_zero_count']}/5 |")
    lines += ["", "## Interpretation and Pareto view", "",
              "No composite score was used. Read test MSE and tail risk beside the holding and turnover summaries and inspect `test_pareto_comparisons.png`; a regularizer is a useful tradeoff only where reduced exposure or turnover is accompanied by an acceptable hedging-error change. The across-seed SD captures variability between seed-level results, while each mean-P&L CI reflects path sampling within one seed.",
              "",
              "This is a five-seed small-scale experiment. Five seeds do not establish statistical significance. Candidate effects should be judged by consistency across seeds and by the size of changes relative to both path-level CIs and seed-to-seed SDs. Validation selected checkpoints; test outcomes were descriptive and did not influence any decision.",
              "",
              "## Reproducibility and limitations", "",
              f"- Exact configuration, candidate coefficients, seed IDs, path counts, and simulator settings are in `config.yaml`; each seed/candidate has its own `config.yaml` and full training history.",
              "- Root and independent split stream seeds are copied from Stage 8E. Split path arrays and their fingerprints are retained per seed.",
              "- Best and last checkpoints are under `checkpoints/`; selected checkpoint identity and exact restoration checks are recorded per run.",
              f"- Runtime: {elapsed:.1f} seconds on CPU; hardware details are in `hardware.json`.",
              "- All 35 configured runs completed; aggregate outputs list their per-seed values. No Stage 5–8 artifact was overwritten.", "",
              "## Artifacts", "",
              "- `aggregate_metrics.json`, `aggregate_metrics.csv`, `per_seed_candidate_metrics.csv`, `paired_comparisons.json`"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    e_cfg = yaml.safe_load((PHASE_E / "config.yaml").read_text(encoding="utf-8"))
    seeds = list(e_cfg["seeds"])
    if len(seeds) != 5 or 314159 not in seeds:
        raise RuntimeError(f"unexpected Stage 8E seed identities: {seeds}")
    base_cfg = yaml.safe_load((PHASE_E / "seed_314159" / "config.yaml").read_text(encoding="utf-8"))
    h = base_cfg["heston"]
    cfg = {
        "stage": "9B", "seeds": seeds,
        "n_train_paths": 2000, "n_val_paths": 1000, "n_test_paths": 2000,
        "n_steps": 30, "n_substeps": 16, "T": base_cfg["T"],
        "s0": base_cfg["s0"], "strike": base_cfg["strike"], "payoff": "call",
        "heston": h, "integral_rule": base_cfg["integral_rule"],
        "cost_eps": 0.0, "risk": "mse", "p0": base_cfg["p0"],
        "optimizer": "Adam", "lr": 0.005, "batch_size": 256,
        "n_iters": 500, "eval_every": 10, "normalization": "layernorm",
        "recurrent_scale": [1.0, 25.0], "output_scale": [1.0, 25.0],
        "regularization_scale": [1.0, 25.0], "grad_clip_norm": None,
        "device": "cpu", "torch_num_threads": 1,
        "checkpoint_selection": "raw_validation_mse",
        "candidates": {k: {"position_reg": v[0], "turnover_reg": v[1]} for k, v in CANDIDATES.items()},
        "data_source": "Stage 8E saved path pools, each verified against its stored SHA-256 fingerprints",
    }
    (OUT / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    hardware = {"python": platform.python_version(), "platform": platform.platform(),
                "processor": platform.processor(), "cpu_count": os.cpu_count(),
                "torch": torch.__version__, "numpy": np.__version__,
                "device": "cpu", "torch_num_threads": torch.get_num_threads()}
    (OUT / "hardware.json").write_text(json.dumps(hardware, indent=2), encoding="utf-8")

    pools_by_seed = {seed: _prepare_seed(seed, cfg) for seed in seeds}
    reference = json.loads((PHASE_E / "seed_314159" / "training_history.json").read_text(encoding="utf-8"))
    phase_d_reference = json.loads((ROOT / "results/heston_stage8_training/phase_d_learning_rate/history_fixed_0p005.json").read_text(encoding="utf-8"))
    for key in ("train_loss", "train_base_objective", "grad_norm", "val_objective", "eval_iteration"):
        if not np.array_equal(np.asarray(reference[key]), np.asarray(phase_d_reference[key])):
            raise RuntimeError(f"Stage 8E and Stage 8D reference histories disagree for {key}; stopping")
    expected_batch_hash = phase_d_reference.get("batch_sequence_sha256")
    if not expected_batch_hash:
        raise RuntimeError("Stage 8D reference is missing its minibatch-index hash; stopping")
    rows = []
    hash_by_seed = {}
    total_runs = len(seeds) * len(CANDIDATES)
    done = 0
    # Reference seed baseline is deliberately first and is a hard stop gate.
    first = _run_candidate(314159, "A_baseline", 0.0, 0.0, cfg,
                           pools_by_seed[314159], reference_history=reference,
                           reference_batch_hash=expected_batch_hash)
    rows.append(first); done += 1
    print(f"Baseline reproduction passed ({done}/{total_runs}); continuing.", flush=True)
    hash_by_seed.setdefault(314159, {})["A_baseline"] = first["history"]["batch_sequence_sha256"]
    for seed in seeds:
        for candidate, (p_reg, t_reg) in CANDIDATES.items():
            if seed == 314159 and candidate == "A_baseline":
                continue
            row = _run_candidate(seed, candidate, p_reg, t_reg, cfg, pools_by_seed[seed])
            rows.append(row); done += 1
            hash_by_seed.setdefault(seed, {})[candidate] = row["history"]["batch_sequence_sha256"]
            print(f"Completed {done}/{total_runs}: seed={seed}, candidate={candidate}, selected={row['optimized']['selected_update']}", flush=True)
    if len(rows) != total_runs:
        raise RuntimeError(f"completed {len(rows)} of {total_runs} runs")
    for seed, hashes in hash_by_seed.items():
        if len(set(hashes.values())) != 1 or len(hashes) != len(CANDIDATES):
            raise RuntimeError(f"seed {seed}: candidate minibatch sequences differ or are incomplete")
    (OUT / "batch_sequence_verification.json").write_text(json.dumps({
        str(s): {"same_across_all_candidates": len(set(v.values())) == 1,
                 "sha256": next(iter(v.values())), "candidate_count": len(v)}
        for s, v in hash_by_seed.items()
    }, indent=2), encoding="utf-8")
    frozen = [{"seed": r["seed"], "candidate": r["candidate"],
               "selected_update": r["optimized"]["selected_update"],
               "raw_validation_mse": r["optimized"]["best_raw_validation_mse"],
               "checkpoint_restore_verified": r["optimized"]["checkpoint_restore_verified"]}
              for r in rows]
    (OUT / "all_checkpoints_frozen.json").write_text(json.dumps({
        "all_35_runs_frozen": len(frozen) == 35,
        "test_data_opened": False,
        "selection_criterion": "raw full-pool validation MSE",
        "checkpoints": frozen,
    }, indent=2), encoding="utf-8")

    # Only after the complete 35-run selection table is frozen, open the test pools.
    pnl_by_seed_candidate = {}
    test_paths_by_seed = {}
    test_results = []
    for seed in seeds:
        source = pools_by_seed[seed][4]
        source_fp = pools_by_seed[seed][6]
        with np.load(source / "paths.npz") as data:
            S_test, V_test = data["S_test"].copy(), data["V_test"].copy()
        if _hash_array(S_test) != source_fp["test"]["S"] or _hash_array(V_test) != source_fp["test"]["V"]:
            raise RuntimeError(f"seed {seed}: independent test pool fingerprint mismatch")
        test_paths_by_seed[seed] = (S_test, V_test)
        (OUT / f"seed_{seed}" / "data_fingerprints.json").write_text(json.dumps(source_fp, indent=2), encoding="utf-8")
        seed_rows = [r for r in rows if r["seed"] == seed]
        pnl_by_seed_candidate[seed] = {}
        for row in seed_rows:
            feat = make_features_heston(torch.as_tensor(S_test, dtype=torch.float32),
                                        torch.as_tensor(V_test, dtype=torch.float32),
                                        cfg["s0"], h["b"])
            delta = _predict(row["model"], feat)
            Z_test = np.maximum(S_test[:, -1, 0] - cfg["strike"], 0.0)
            met = _metrics(S_test, delta, Z_test, cfg["p0"])
            pnl_by_seed_candidate[seed][row["candidate"]] = met.pop("pnl_paths")
            row["test"] = met
            row["test_delta"] = delta
            test_results.append({"seed": seed, "candidate": row["candidate"], "metrics": met})
    (OUT / "test_evaluation_gate.json").write_text(json.dumps({
        "all_candidate_checkpoints_frozen_before_test": True,
        "test_paths_shared_within_seed": True,
        "different_seed_paths_treated_as_paired": False,
        "test_evaluations": len(test_results),
    }, indent=2), encoding="utf-8")
    paired = {"within_seed_candidate_minus_baseline_pnl": {}, "aggregate": {}}
    for candidate in CANDIDATES:
        if candidate == "A_baseline":
            continue
        rows_pair = {}
        rows_mse = {}
        for seed in seeds:
            result = _paired(pnl_by_seed_candidate[seed][candidate], pnl_by_seed_candidate[seed]["A_baseline"])
            rows_pair[str(seed)] = result
            candidate_sq = pnl_by_seed_candidate[seed][candidate] ** 2
            baseline_sq = pnl_by_seed_candidate[seed]["A_baseline"] ** 2
            rows_mse[str(seed)] = _paired(candidate_sq, baseline_sq)
        means = np.asarray([v["mean_difference"] for v in rows_pair.values()])
        mse_means = np.asarray([v["mean_difference"] for v in rows_mse.values()])
        paired["within_seed_candidate_minus_baseline_pnl"][candidate] = rows_pair
        paired.setdefault("within_seed_candidate_minus_baseline_squared_pnl", {})[candidate] = rows_mse
        paired["aggregate"][candidate] = {
            "mean_across_seed_mean_differences": float(means.mean()),
            "sd_across_seed_mean_differences": float(means.std(ddof=1)),
            "seed_ci_excludes_zero_count": int(sum(not (v["ci95"][0] <= 0 <= v["ci95"][1]) for v in rows_pair.values())),
            "mean_paired_mse_difference_across_seed_means": float(mse_means.mean()),
            "sd_paired_mse_difference_across_seed_means": float(mse_means.std(ddof=1)),
        }
    (OUT / "paired_comparisons.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")

    for seed in seeds:
        seed_dir = OUT / f"seed_{seed}"
        arrays = {f"pnl_{c}": pnl_by_seed_candidate[seed][c] for c in CANDIDATES}
        arrays.update({f"delta_{r['candidate']}": r["test_delta"] for r in rows if r["seed"] == seed})
        np.savez_compressed(seed_dir / "test_pathwise_results.npz", **arrays)
        S_test, V_test = test_paths_by_seed[seed]
        np.savez_compressed(seed_dir / "test_paths.npz", S_test=S_test, V_test=V_test)
        (seed_dir / "test_metrics.json").write_text(json.dumps({
            c: next(r["metrics"] for r in test_results if r["seed"] == seed and r["candidate"] == c)
            for c in CANDIDATES
        }, indent=2), encoding="utf-8")
    (OUT / "test_metrics.json").write_text(json.dumps({"seeds": seeds, "results": test_results}, indent=2), encoding="utf-8")

    aggregate = _aggregate(rows)
    (OUT / "aggregate_metrics.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    with (OUT / "aggregate_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["candidate", "metric", "mean", "sd_across_seeds", "values_by_seed"])
        for candidate, values in aggregate.items():
            for metric, stats in values.items():
                if isinstance(stats, dict):
                    w.writerow([candidate, metric, stats["mean"], stats["sd_across_seeds"], json.dumps(stats["values_by_seed"])])
                elif metric == "validation_deterioration_count":
                    w.writerow([candidate, metric, stats, "", ""])
    with (OUT / "per_seed_candidate_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["seed", "candidate", "position_reg", "turnover_reg", "selected_update",
                  "initial_train_mse", "final_train_mse", "selected_train_mse", "raw_val_mse",
                  "regularized_val_objective", "position_penalty", "turnover_penalty", "train_val_gap",
                  "test_mse", "mean_pnl", "mean_pnl_se", "std_pnl", "cvar95", "cvar99",
                  "stock_holding_p95", "swap_holding_p95", "stock_turnover", "swap_turnover", "total_turnover"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            o, t = r["optimized"], r["test"]
            w.writerow({"seed": r["seed"], "candidate": r["candidate"], "position_reg": r["position_reg"],
                        "turnover_reg": r["turnover_reg"], "selected_update": o["selected_update"],
                        "initial_train_mse": o["initial_train_mse"], "final_train_mse": o["final_train_mse_update_500"],
                        "selected_train_mse": o["selected_checkpoint_train_mse"],
                        "raw_val_mse": o["raw_validation_mse_at_selected"],
                        "regularized_val_objective": o["regularized_validation_objective_at_selected"],
                        "position_penalty": o["position_penalty_at_selected"], "turnover_penalty": o["turnover_penalty_at_selected"],
                        "train_val_gap": o["training_validation_gap_at_selected"], "test_mse": t["mse"],
                        "mean_pnl": t["mean_pnl"], "mean_pnl_se": t["mean_pnl_se"], "std_pnl": t["std_pnl"],
                        "cvar95": t["cvar95_loss"], "cvar99": t["cvar99_loss"],
                        "stock_holding_p95": t["holding_abs"]["stock"]["p95"],
                        "swap_holding_p95": t["holding_abs"]["variance_swap"]["p95"],
                        "stock_turnover": t["turnover_by_instrument"]["stock"],
                        "swap_turnover": t["turnover_by_instrument"]["variance_swap"],
                        "total_turnover": t["total_turnover"]})
    _plots(rows)
    elapsed = time.perf_counter() - started
    (OUT / "runtime.json").write_text(json.dumps({"elapsed_seconds": elapsed, "hardware": hardware}, indent=2), encoding="utf-8")
    baseline_check = json.loads((OUT / "baseline_reproduction_check.json").read_text(encoding="utf-8"))
    _write_report(rows, aggregate, seeds, cfg, elapsed, baseline_check)
    print(f"Stage 9B completed: {len(rows)} runs. Report saved to {OUT / 'report.md'}")


if __name__ == "__main__":
    main()
