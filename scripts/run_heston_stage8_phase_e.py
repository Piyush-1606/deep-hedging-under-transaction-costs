"""Run Stage 8E independent-seed robustness pilots for Heston Deep Hedging."""
from __future__ import annotations

import hashlib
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

from deephedge.models.features import make_features_heston
from deephedge.models.strategy import DeepHedge
from deephedge.payoffs import european_call
from deephedge.portfolio import terminal_pnl_breakdown
from deephedge.pricing.heston_exact import heston_call_price
from deephedge.risk import empirical_cvar
from deephedge.simulators.heston import simulate_heston
from deephedge.train import load_checkpoint, train
from deephedge.utils.seeding import make_rng


ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "results/heston_stage8_training/phase_b_baseline/config.yaml"
OUT = ROOT / "results/heston_stage8_training/phase_e_seed_robustness"
SEEDS = (314159, 271828, 161803, 8675309, 20261130)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def _simulate(cfg, seed, split):
    h = cfg["heston"]
    return simulate_heston(
        cfg[f"n_{split}_paths"], cfg["n_steps"], cfg["T"], cfg["s0"],
        h["v0"], h["alpha"], h["b"], h["rho"], h["sigma"],
        make_rng(seed, split), integral_rule=cfg["integral_rule"],
        n_substeps=cfg["n_substeps"],
    )


def _fingerprints(split_data):
    result = {}
    for split, item in split_data.items():
        result[split] = {
            key: hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()
            for key, value in item.items()
        }
    return result


def _new_model(cfg, seed):
    torch.manual_seed(seed)
    return DeepHedge(
        cfg["n_steps"], 2, 2, recurrent=True,
        output_scale=tuple(cfg["output_scale"]),
        recurrent_scale=tuple(cfg["recurrent_scale"]),
        normalization=cfg["normalization"],
    )


@torch.no_grad()
def _predict(model, features, batch_size=512):
    model.eval()
    return np.concatenate([
        model(features[i:i + batch_size]).cpu().numpy()
        for i in range(0, len(features), batch_size)
    ], axis=0)


def _qstats(values):
    values = np.asarray(values).reshape(-1)
    return {
        "p50": float(np.quantile(values, .50)),
        "p95": float(np.quantile(values, .95)),
        "p99": float(np.quantile(values, .99)),
        "max": float(values.max()),
    }


def _evaluate(S, delta, Z, p0):
    breakdown = terminal_pnl_breakdown(
        torch.as_tensor(S, dtype=torch.float64),
        torch.as_tensor(delta, dtype=torch.float64),
        torch.as_tensor(Z, dtype=torch.float64), p0, 0.0,
        liquidate_at_T=False,
    )
    pnl = breakdown["pnl"].cpu().numpy()
    n = pnl.size
    se = pnl.std(ddof=1) / np.sqrt(n)
    abs_delta = np.abs(delta)
    previous = np.concatenate([np.zeros_like(delta[:, :1]), delta[:, :-1]], axis=1)
    trades = np.abs(delta - previous)
    horizon_turnover = trades.sum(axis=1)
    consecutive = np.abs(delta[:, 1:] - delta[:, :-1])
    return {
        "n_paths": int(n),
        "mse": float(np.mean(pnl ** 2)),
        "rmse": float(np.sqrt(np.mean(pnl ** 2))),
        "mean_pnl": float(pnl.mean()),
        "mean_pnl_se": float(se),
        "mean_pnl_ci95": [float(pnl.mean() - 1.96 * se), float(pnl.mean() + 1.96 * se)],
        "std_pnl": float(pnl.std(ddof=1)),
        "cvar95_loss": float(empirical_cvar(torch.as_tensor(-pnl), .95)),
        "cvar99_loss": float(empirical_cvar(torch.as_tensor(-pnl), .99)),
        "holding_abs": {
            "stock": _qstats(abs_delta[:, :, 0]),
            "variance_swap": _qstats(abs_delta[:, :, 1]),
        },
        "turnover_by_instrument": {
            "stock": float(horizon_turnover[:, 0].mean()),
            "variance_swap": float(horizon_turnover[:, 1].mean()),
        },
        "total_turnover": float(horizon_turnover.sum(axis=1).mean()),
        "consecutive_date_abs_change": {
            "stock": _qstats(consecutive[:, :, 0]),
            "variance_swap": _qstats(consecutive[:, :, 1]),
        },
        "pnl_paths": pnl,
    }


def _full_pool_mse(model, S, features, Z, p0):
    delta = _predict(model, features)
    return _evaluate(S, delta, Z, p0), delta


def run_seed(seed, base_cfg, q):
    seed_dir = OUT / f"seed_{seed}"
    (seed_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (seed_dir / "training").mkdir(parents=True, exist_ok=True)
    cfg = {
        **base_cfg,
        "run_name": f"seed_{seed}", "seed": seed,
        "split_seeds": {"train": seed, "val": seed, "test": seed},
        "n_train_paths": 2000, "n_val_paths": 1000, "n_test_paths": 2000,
        "n_steps": 30, "n_substeps": 16,
        "n_iters": 500, "eval_every": 10, "batch_size": 256,
        "lr": 0.005, "risk": "mse", "cost_eps": 0.0, "p0": q,
        "normalization": "layernorm", "recurrent_scale": [1.0, 25.0],
        "output_scale": [1.0, 25.0], "position_reg": 0.0,
        "turnover_reg": 0.0, "grad_clip_norm": None,
        "results_dir": str(seed_dir / "training"),
        "checkpoints_dir": str(seed_dir / "checkpoints"),
        "checkpoint_snapshots_dir": str(seed_dir / "checkpoints" / "snapshots"),
    }
    (seed_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    seed_metadata = {
        "root_seed": seed,
        "train": {"seed": seed, "stream": "train", "stream_id": 0},
        "validation": {"seed": seed, "stream": "val", "stream_id": 1},
        "test": {"seed": seed, "stream": "test", "stream_id": 2},
        "model_initialization_seed": seed,
        "minibatch_generator_seed": seed,
    }
    (seed_dir / "seeds.json").write_text(json.dumps(seed_metadata, indent=2), encoding="utf-8")

    print(f"[{seed}] simulating independent train and validation pools", flush=True)
    train_data = _simulate(cfg, seed, "train")
    val_data = _simulate(cfg, seed, "val")
    S_train, V_train = train_data["S"], train_data["V"]
    S_val, V_val = val_data["S"], val_data["V"]
    Z_train = european_call(S_train[:, -1, 0], cfg["strike"])
    Z_val = european_call(S_val[:, -1, 0], cfg["strike"])
    fingerprints = _fingerprints({"train": {"S": S_train, "V": V_train},
                                  "validation": {"S": S_val, "V": V_val}})

    S_train_t = torch.as_tensor(S_train, dtype=torch.float32)
    V_train_t = torch.as_tensor(V_train, dtype=torch.float32)
    S_val_t = torch.as_tensor(S_val, dtype=torch.float32)
    V_val_t = torch.as_tensor(V_val, dtype=torch.float32)
    features_train = make_features_heston(S_train_t, V_train_t, cfg["s0"], cfg["heston"]["b"])
    features_val = make_features_heston(S_val_t, V_val_t, cfg["s0"], cfg["heston"]["b"])
    Z_train_t = torch.as_tensor(Z_train, dtype=torch.float32)
    Z_val_t = torch.as_tensor(Z_val, dtype=torch.float32)
    torch.set_num_threads(1)
    model = _new_model(cfg, seed)

    # Evaluate the initial model over the complete fixed pools for explicit
    # initial training and validation MSE diagnostics.
    initial_train, _ = _full_pool_mse(model, S_train, features_train, Z_train, q)
    initial_val, _ = _full_pool_mse(model, S_val, features_val, Z_val, q)
    best_model, _, history = train(
        model, S_train_t, features_train, Z_train_t,
        S_val_t, features_val, Z_val_t, cfg,
    )
    history_path = seed_dir / "training" / f"{cfg['run_name']}" / "history.json"
    (seed_dir / "training_history.json").write_text(history_path.read_text(encoding="utf-8"), encoding="utf-8")
    if history["eval_iteration"] != list(range(0, 501, 10)):
        raise RuntimeError(f"seed {seed}: validation was not evaluated at 0,10,...,500")

    selected_idx = int(np.argmin(history["val_objective"]))
    selected_update = int(history["eval_iteration"][selected_idx])
    checkpoint_path = seed_dir / "checkpoints" / cfg["run_name"] / "best.pt"
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    clone = _new_model(cfg, seed)
    loaded_payload = load_checkpoint(checkpoint_path, clone)
    if int(payload["iteration"]) != selected_update or int(loaded_payload["iteration"]) != selected_update:
        raise RuntimeError(f"seed {seed}: checkpoint does not match validation-selected update")
    torch.testing.assert_close(_predict(best_model, features_val[:64]),
                               _predict(clone, features_val[:64]), rtol=0, atol=0)
    if any(not torch.equal(a, b) for a, b in zip(best_model.state_dict().values(), clone.state_dict().values())):
        raise RuntimeError(f"seed {seed}: returned model differs from saved checkpoint")
    (seed_dir / "selection_verification.json").write_text(json.dumps({
        "selection_rule": "minimum full-validation MSE at updates 0,10,...,500",
        "selected_update": selected_update,
        "best_validation_mse": float(history["best_val_objective"]),
        "checkpoint_update": int(payload["iteration"]),
        "round_trip_outputs_exact": True,
        "returned_model_state_matches_checkpoint": True,
        "test_used_for_selection": False,
    }, indent=2), encoding="utf-8")

    selected_train, delta_train = _full_pool_mse(best_model, S_train, features_train, Z_train, q)
    selected_val, delta_val = _full_pool_mse(best_model, S_val, features_val, Z_val, q)
    final_model = _new_model(cfg, seed)
    final_payload = load_checkpoint(seed_dir / "checkpoints" / cfg["run_name"] / "last.pt", final_model)
    final_train, _ = _full_pool_mse(final_model, S_train, features_train, Z_train, q)
    val_at_100 = float(history["val_objective"][history["eval_iteration"].index(100)])
    train_mse_history = []
    val_mse_history = [float(x) for x in history["val_objective"]]
    for it in history["eval_iteration"]:
        snapshot = seed_dir / "checkpoints" / "snapshots" / f"iteration_{it:06d}.pt"
        snapshot_model = _new_model(cfg, seed)
        load_checkpoint(snapshot, snapshot_model)
        metric, _ = _full_pool_mse(snapshot_model, S_train, features_train, Z_train, q)
        train_mse_history.append(metric["mse"])

    optimization = {
        "gradient_norm_p50_p95_max": [float(x) for x in np.quantile(history["grad_norm"], [.5, .95, 1.])],
        "gradient_max_component_abs": float(np.max(history["grad_max_abs"])),
        "gradients_finite": bool(np.isfinite(history["grad_norm"]).all() and np.isfinite(history["grad_max_abs"]).all()),
        "training_losses_finite": bool(np.isfinite(history["train_loss"]).all()),
        "validation_losses_finite": bool(np.isfinite(history["val_objective"]).all()),
        "nonfinite_train_loss_count": int((~np.isfinite(history["train_loss"])).sum()),
        "nonfinite_gradient_norm_count": int((~np.isfinite(history["grad_norm"])).sum()),
        "clipping_enabled": False,
        "learning_rate_values": sorted(set(float(x) for x in history["learning_rate"])),
        "selected_train_mse": selected_train["mse"],
        "selected_validation_mse": selected_val["mse"],
        "train_validation_gap": selected_val["mse"] - selected_train["mse"],
        "initial_train_mse": initial_train["mse"],
        "initial_validation_mse": initial_val["mse"],
        "final_validation_mse": float(history["val_objective"][-1]),
        "validation_deteriorated_after_best": bool(history["val_objective"][-1] > history["best_val_objective"]),
        "training_mse_at_eval": train_mse_history,
        "validation_mse_at_eval": val_mse_history,
    }
    (seed_dir / "optimization_diagnostics.json").write_text(json.dumps(_jsonable(optimization), indent=2), encoding="utf-8")

    # Selection is now frozen. Only now simulate/open this seed's independent test pool.
    (seed_dir / "test_selection_gate.json").write_text(json.dumps({
        "validation_checkpoint_frozen": True,
        "selected_update": selected_update,
        "test_generated_after_selection": True,
    }, indent=2), encoding="utf-8")
    print(f"[{seed}] validation selected update {selected_update}; simulating test", flush=True)
    test_data = _simulate(cfg, seed, "test")
    S_test, V_test = test_data["S"], test_data["V"]
    Z_test = european_call(S_test[:, -1, 0], cfg["strike"])
    features_test = make_features_heston(
        torch.as_tensor(S_test, dtype=torch.float32),
        torch.as_tensor(V_test, dtype=torch.float32), cfg["s0"], cfg["heston"]["b"],
    )
    test_fingerprint = _fingerprints({"test": {"S": S_test, "V": V_test, "Z": Z_test}})
    test_result, delta_test = _full_pool_mse(best_model, S_test, features_test, Z_test, q)
    unhedged_delta = np.zeros_like(delta_test)
    unhedged = _evaluate(S_test, unhedged_delta, Z_test, q)
    paired = test_result["pnl_paths"] - unhedged["pnl_paths"]
    paired_se = paired.std(ddof=1) / np.sqrt(paired.size)
    test_result["paired_vs_unhedged"] = {
        "mean_pnl_difference_model_minus_unhedged": float(paired.mean()),
        "se": float(paired_se),
        "ci95": [float(paired.mean() - 1.96 * paired_se), float(paired.mean() + 1.96 * paired_se)],
        "test_paths_are_paired_within_seed": True,
    }
    test_pnl = test_result.pop("pnl_paths")
    unhedged_pnl = unhedged.pop("pnl_paths")
    (seed_dir / "test_metrics.json").write_text(json.dumps(_jsonable({
        "selected_update": selected_update,
        "deep_hedge": test_result,
        "unhedged": unhedged,
        "test_used_for_selection": False,
    }), indent=2), encoding="utf-8")
    np.savez_compressed(seed_dir / "test_pathwise_results.npz",
                        pnl_deep_hedge=test_pnl, pnl_unhedged=unhedged_pnl)

    # Persist all split arrays for exact repeatability; test arrays are written only post-selection.
    np.savez_compressed(seed_dir / "paths.npz", S_train=S_train, V_train=V_train,
                        S_val=S_val, V_val=V_val, S_test=S_test, V_test=V_test, Z_test=Z_test)
    np.savez_compressed(seed_dir / "selected_holdings.npz", delta_train=delta_train,
                        delta_validation=delta_val, delta_test=delta_test)
    (seed_dir / "data_fingerprints.json").write_text(json.dumps({**fingerprints, **test_fingerprint}, indent=2), encoding="utf-8")
    (seed_dir / "training_history.json").write_text(json.dumps(_jsonable(history), indent=2), encoding="utf-8")
    return {
        "seed": seed, "selected_update": selected_update,
        "initial_train_mse": initial_train["mse"],
        "final_train_mse": final_train["mse"],
        "selected_train_mse": selected_train["mse"],
        "validation_mse_at_update_100": val_at_100,
        "last_update_train_mse": final_train["mse"],
        "best_validation_mse": float(history["best_val_objective"]),
        "final_validation_mse": float(history["val_objective"][-1]),
        "selected_train_validation_gap": selected_val["mse"] - selected_train["mse"],
        "validation_deteriorated_after_best": bool(history["val_objective"][-1] > history["best_val_objective"]),
        "validation_improved_after_update_100": bool(history["best_val_objective"] < val_at_100),
        "validation_improvement_from_update_100": val_at_100 - float(history["best_val_objective"]),
        "test": test_result,
        "unhedged": unhedged,
        "gradient_norm_p50_p95_max": optimization["gradient_norm_p50_p95_max"],
        "gradients_finite": optimization["gradients_finite"],
        "val_holding": selected_val["holding_abs"],
        "val_turnover": selected_val["total_turnover"],
        "history": history,
        "runtime_seconds": float(history["total_wall_time"]),
    }


def _aggregate(rows):
    keys = {
        "best_validation_mse": lambda r: r["best_validation_mse"],
        "test_mse": lambda r: r["test"]["mse"],
        "test_std_pnl": lambda r: r["test"]["std_pnl"],
        "test_cvar95_loss": lambda r: r["test"]["cvar95_loss"],
        "test_cvar99_loss": lambda r: r["test"]["cvar99_loss"],
        "variance_swap_holding_abs_p95": lambda r: r["test"]["holding_abs"]["variance_swap"]["p95"],
        "variance_swap_turnover": lambda r: r["test"]["turnover_by_instrument"]["variance_swap"],
    }
    agg = {}
    for name, getter in keys.items():
        values = np.asarray([getter(r) for r in rows], dtype=float)
        agg[name] = {"mean_across_seeds": float(values.mean()),
                     "std_across_seeds_ddof1": float(values.std(ddof=1)),
                     "values_by_seed": values.tolist()}
    counts = {}
    for r in rows:
        counts[str(r["selected_update"])] = counts.get(str(r["selected_update"]), 0) + 1
    agg["selected_update_distribution"] = counts
    agg["mean_pnl_pathwise_se_mean"] = float(np.mean([r["test"]["mean_pnl_se"] for r in rows]))
    return agg


def _plots(rows):
    fig, ax = plt.subplots(figsize=(9, 5))
    for row in rows:
        h = row["history"]
        ax.plot(h["eval_iteration"], h["val_objective"], marker=".", ms=3, label=str(row["seed"]))
    ax.set(xlabel="Update", ylabel="Full validation MSE", title="Validation histories by seed")
    ax.legend(title="Seed"); fig.tight_layout(); fig.savefig(OUT / "validation_curves_by_seed.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for row in rows:
        h = row["history"]
        smooth = np.convolve(np.asarray(h["train_loss"]), np.ones(10) / 10, mode="valid")
        ax.plot(np.arange(10, len(h["train_loss"]) + 1), smooth, label=str(row["seed"]))
    ax.set(xlabel="Update", ylabel="10-update mean minibatch MSE", title="Training histories by seed")
    ax.legend(title="Seed"); fig.tight_layout(); fig.savefig(OUT / "training_curves_by_seed.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for row in rows:
        with np.load(OUT / f"seed_{row['seed']}" / "test_pathwise_results.npz") as data:
            x = data["pnl_deep_hedge"]
        ax.hist(x, bins=45, density=True, histtype="step", label=str(row["seed"]))
    ax.set(xlabel="Terminal P&L", ylabel="Density", title="Independent test P&L distributions by seed")
    ax.legend(title="Seed"); fig.tight_layout(); fig.savefig(OUT / "test_pnl_distributions_by_seed.png", dpi=160); plt.close(fig)

    seeds = [str(r["seed"]) for r in rows]
    stock = [r["test"]["holding_abs"]["stock"]["p95"] for r in rows]
    swap = [r["test"]["holding_abs"]["variance_swap"]["p95"] for r in rows]
    turnover = [r["test"]["turnover_by_instrument"]["variance_swap"] for r in rows]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    axs[0].bar(seeds, stock); axs[0].set_title("Stock |holding| P95")
    axs[1].bar(seeds, swap); axs[1].set_title("Variance-swap |holding| P95")
    axs[2].bar(seeds, turnover); axs[2].set_title("Swap horizon turnover")
    for ax in axs: ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(OUT / "holdings_turnover_by_seed.png", dpi=160); plt.close(fig)


def _write_report(rows, aggregate, cfg, hardware, total_seconds):
    lines = [
        "# Stage 8E: independent-seed robustness pilot", "",
        "## Methodology", "",
        f"Five independent root seeds were run: `{', '.join(map(str, SEEDS))}`. Each seed generated its own fixed train (2,000), validation (1,000), and independent test (2,000) paths using `make_rng(seed, stream)` with distinct train/val/test stream IDs. Each model initialization and minibatch generator used that seed. Training used the unchanged LayerNorm architecture, recurrence/output scales `[1, 25]`, Adam at 0.005, batch 256, 500 updates, MSE objective, zero costs, and validation every 10 updates including update 0.",
        "",
        "Checkpoint selection used full validation MSE only. The selected checkpoint was reloaded and its evaluation outputs and model state were checked for exact equality. Each test pool was generated and evaluated only after that seed's selection record was written. Test paths were used once for final per-seed evaluation. P&L CVaR uses the loss convention `loss = -P&L`; the no-hedge comparison is paired only within the same seed's test paths.",
        "",
        "## Per-seed training and validation", "",
        "| Seed | Initial train MSE | Final train MSE (update 500) | Validation MSE at update 100 | Best validation MSE | Final validation MSE | Selected update | Selected train–validation gap | Improved after update 100? | Worsened after best? | Gradient norm P50/P95/max |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|",
    ]
    for r in rows:
        g = "/".join(f"{x:.3f}" for x in r["gradient_norm_p50_p95_max"])
        lines.append(f"| {r['seed']} | {r['initial_train_mse']:.5f} | {r['final_train_mse']:.5f} | {r['validation_mse_at_update_100']:.5f} | {r['best_validation_mse']:.5f} | {r['final_validation_mse']:.5f} | {r['selected_update']} | {r['selected_train_validation_gap']:.5f} | {'yes' if r['validation_improved_after_update_100'] else 'no'} | {'yes' if r['validation_deteriorated_after_best'] else 'no'} | {g} |")
    lines += ["", "## Per-seed test performance", "",
              "| Seed | Test MSE | Mean P&L (SE), 95% CI | P&L SD | CVaR95 | CVaR99 | Paired MSE reduction vs no hedge |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        t, u = r["test"], r["unhedged"]
        paired = t["paired_vs_unhedged"]
        reduction = u["mse"] - t["mse"]
        lines.append(f"| {r['seed']} | {t['mse']:.5f} | {t['mean_pnl']:.5f} ({t['mean_pnl_se']:.5f}), [{t['mean_pnl_ci95'][0]:.5f}, {t['mean_pnl_ci95'][1]:.5f}] | {t['std_pnl']:.5f} | {t['cvar95_loss']:.5f} | {t['cvar99_loss']:.5f} | {reduction:.5f} |")
    lines += ["", "## Per-seed hedging behaviour", "",
              "| Seed | Stock abs P50/P95/max | Swap abs P50/P95/max | Turnover stock / swap / total | Consecutive-date change P95 stock / swap |",
              "|---:|---:|---:|---:|---:|"]
    for r in rows:
        t = r["test"]; h = t["holding_abs"]; q = t["turnover_by_instrument"]
        cs = t["consecutive_date_abs_change"]
        stock = h["stock"]; swap = h["variance_swap"]
        lines.append(f"| {r['seed']} | {stock['p50']:.3f}/{stock['p95']:.3f}/{stock['max']:.3f} | {swap['p50']:.2f}/{swap['p95']:.2f}/{swap['max']:.2f} | {q['stock']:.2f} / {q['variance_swap']:.2f} / {t['total_turnover']:.2f} | {cs['stock']['p95']:.3f} / {cs['variance_swap']['p95']:.2f} |")
    lines += ["", "## Across-seed aggregate", "",
              "Reported standard deviations below are sample SD across seeds (ddof=1), not path-level Monte Carlo standard errors.", "",
              "| Metric | Mean across seeds | SD across seeds | Values by seed |", "|---|---:|---:|---|"]
    for name, entry in aggregate.items():
        if isinstance(entry, dict) and "mean_across_seeds" in entry:
            lines.append(f"| {name} | {entry['mean_across_seeds']:.5f} | {entry['std_across_seeds_ddof1']:.5f} | {', '.join(f'{v:.4f}' for v in entry['values_by_seed'])} |")
    lines += [f"| Selected update distribution | — | — | `{json.dumps(aggregate['selected_update_distribution'], sort_keys=True)}` |", "",
              "## Interpretation", "",
              "This is a small-scale, five-seed pilot, not definitive statistical evidence. The paired P&L comparison against no hedge is computed within each seed only; paths across different seeds are independent and are not treated as paired. Path-level confidence intervals quantify Monte Carlo uncertainty conditional on a seed, while the aggregate SD describes seed-to-seed variation.", "",
              "The Stage 8C longer-training finding is assessed seed by seed by comparing validation MSE at update 100 with the best validation MSE through update 500; this comparison uses validation only. The selected-update distribution shows whether update 430 is typical. Validation deterioration is assessed by comparing final validation MSE with the best validation MSE for each seed. Holding and turnover variability is shown separately; lower MSE alongside larger variance-swap exposure is not automatically an economically preferable hedge. The evidence here does not establish robustness beyond this fixed small pilot.", "",
              "## Reproducibility and limitations", "",
              f"- Exact Heston parameters, horizon, simulator substeps, accounting and training settings are saved in `config.yaml` and per-seed `config.yaml` files. Root and stream seeds are saved in each seed directory.",
              "- Split path arrays are saved under each seed; SHA-256 fingerprints are also recorded.",
              "- Checkpoint iteration and exact output/state round-trip checks are saved per seed.",
              "- CPU/environment metadata: `hardware.json`; total elapsed time: " + f"{total_seconds:.1f} seconds.",
              "- No model selection or tuning used test outcomes. No prior Stage 5–8D artifacts were overwritten.",
              "- Results are limited by 2,000 test paths per seed, five seeds, one fixed configuration, and the stochastic variability of short-maturity Heston paths.", "",
              "## Artifacts", "",
              "- `aggregate_metrics.json`, `aggregate_metrics.csv`, `per_seed_summary.csv`",
              "- `validation_curves_by_seed.png`, `training_curves_by_seed.png`, `test_pnl_distributions_by_seed.png`, `holdings_turnover_by_seed.png`",
              "- `seed_<id>/` contains configuration, seeds, data fingerprints, split data, full history, checkpoints, selected holdings, diagnostics, test metrics and paired path P&L.", ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    base = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    h = base["heston"]
    q = float(heston_call_price(base["s0"], base["strike"], base["T"], h["v0"], h["alpha"], h["b"], h["rho"], h["sigma"]))
    common = {
        "n_train_paths": 2000, "n_val_paths": 1000, "n_test_paths": 2000,
        "n_steps": 30, "n_substeps": 16, "T": base["T"], "s0": base["s0"],
        "strike": base["strike"], "payoff": "call", "heston": h,
        "integral_rule": base["integral_rule"], "cost_eps": 0.0,
        "risk": "mse", "batch_size": 256, "lr": 0.005,
        "n_iters": 500, "eval_every": 10, "normalization": "layernorm",
        "recurrent_scale": [1.0, 25.0], "output_scale": [1.0, 25.0],
        "position_reg": 0.0, "turnover_reg": 0.0, "grad_clip_norm": None,
        "p0": q, "torch_num_threads": 1, "device": "cpu",
    }
    config = {**common, "stage": "8E", "seeds": list(SEEDS), "seed_scheme": "same integer root seed for model/data/minibatches; SeedSequence([root, stream_id]) for split streams"}
    (OUT / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    hardware = {
        "python": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "torch": torch.__version__, "numpy": np.__version__,
        "device": "cpu", "torch_num_threads": torch.get_num_threads(),
    }
    (OUT / "hardware.json").write_text(json.dumps(hardware, indent=2), encoding="utf-8")
    (OUT / "exact_option_price.json").write_text(json.dumps({"price": q, "pricing_module": "deephedge.pricing.heston_exact.heston_call_price"}, indent=2), encoding="utf-8")

    rows = []
    for seed in SEEDS:
        rows.append(run_seed(seed, common, q))
        # Release substantial per-seed arrays before the next run.
        import gc
        gc.collect()
    aggregate = _aggregate(rows)
    # Full histories contain Python lists and are useful for regenerating plots/report.
    summary_rows = [{k: v for k, v in row.items() if k != "history"} for row in rows]
    (OUT / "aggregate_metrics.json").write_text(json.dumps(_jsonable({"per_seed": summary_rows, "aggregate": aggregate}), indent=2), encoding="utf-8")
    import csv
    with (OUT / "aggregate_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["metric", "mean_across_seeds", "sd_across_seeds_ddof1", "values_by_seed"])
        for name, entry in aggregate.items():
            if isinstance(entry, dict) and "mean_across_seeds" in entry:
                writer.writerow([name, entry["mean_across_seeds"], entry["std_across_seeds_ddof1"], json.dumps(entry["values_by_seed"])])
        writer.writerow(["selected_update_distribution", "", "", json.dumps(aggregate["selected_update_distribution"], sort_keys=True)])
    with (OUT / "per_seed_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "initial_train_mse", "final_train_mse", "best_validation_mse", "final_validation_mse", "selected_update", "test_mse", "test_std_pnl", "test_cvar95", "test_cvar99", "variance_swap_holding_p95", "variance_swap_turnover", "validation_deteriorated"])
        writer.writeheader()
        for r in rows:
            writer.writerow({"seed": r["seed"], "initial_train_mse": r["initial_train_mse"], "final_train_mse": r["final_train_mse"], "best_validation_mse": r["best_validation_mse"], "final_validation_mse": r["final_validation_mse"], "selected_update": r["selected_update"], "test_mse": r["test"]["mse"], "test_std_pnl": r["test"]["std_pnl"], "test_cvar95": r["test"]["cvar95_loss"], "test_cvar99": r["test"]["cvar99_loss"], "variance_swap_holding_p95": r["test"]["holding_abs"]["variance_swap"]["p95"], "variance_swap_turnover": r["test"]["turnover_by_instrument"]["variance_swap"], "validation_deteriorated": r["validation_deteriorated_after_best"]})
    _plots(rows)
    elapsed = time.perf_counter() - start
    (OUT / "runtime.json").write_text(json.dumps({"elapsed_seconds": elapsed, "hardware": hardware}, indent=2), encoding="utf-8")
    _write_report(rows, aggregate, config, hardware, elapsed)
    print((OUT / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
