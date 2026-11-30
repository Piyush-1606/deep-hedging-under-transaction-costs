"""Plan or run Stage 9D cost-aware Heston Deep Hedging experiments.

Run ``--dry-run`` first to validate and save an immutable 30-run plan. The
separate ``--run`` command executes that plan and refuses to overwrite results.
Test arrays are not opened until all training checkpoints have been selected.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import time
import uuid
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
from deephedge.risk import empirical_cvar
from deephedge.train import load_checkpoint, train


ROOT = Path(__file__).resolve().parents[1]
STAGE9B = ROOT / "results/heston_stage9/phase_b_regularization"
OUT = ROOT / "results/heston_stage9/phase_d_cost_aware_training"
EXPECTED_SEEDS = (314159, 271828, 161803, 8675309, 20261130)
TARGET_EPSILONS = (0.0005, 0.001, 0.0025)
COST_POLICIES = {
    "unregularized": {"position_reg": 0.0, "turnover_reg": 0.0},
    "turnover_001": {"position_reg": 0.0, "turnover_reg": 0.01},
}
EVALUATION_EPSILONS = TARGET_EPSILONS
RUN_STATUS = OUT / "experiment_status.json"
EVALUATION_DIR = OUT / "evaluation"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _atomic_json(path: Path, value: dict) -> None:
    _atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _set_status(state: str, *, phase: str | None = None, detail: str | None = None) -> None:
    allowed = {"planned", "training_in_progress", "all_checkpoints_frozen",
               "evaluation_in_progress", "evaluation_completed", "reporting_in_progress",
               "reporting_completed", "failed"}
    if state not in allowed:
        raise ValueError(f"unknown experiment state {state}")
    current = {}
    if RUN_STATUS.is_file():
        current = json.loads(RUN_STATUS.read_text(encoding="utf-8"))
    record = {**current, "state": state, "updated_unix_time": time.time()}
    if phase is not None:
        record["phase"] = phase
    if detail is not None:
        record["detail"] = detail
    elif state != "failed":
        record.pop("detail", None)
    _atomic_json(RUN_STATUS, record)


def _canonical_fingerprint(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _baseline_architecture(cfg: dict) -> DeepHedge:
    return DeepHedge(int(cfg["n_steps"]), 2, 2, recurrent=True,
                     output_scale=tuple(cfg["output_scale"]),
                     recurrent_scale=tuple(cfg["recurrent_scale"]),
                     normalization=cfg["normalization"])


def _verify_baseline(seed: int, baseline_cfg: dict, cfg_path: Path,
                     checkpoint_path: Path, selection: dict) -> dict:
    expected_run = f"seed_{seed}_A_baseline"
    if int(baseline_cfg.get("seed", -1)) != seed or baseline_cfg.get("run_name") != expected_run:
        raise ValueError(f"seed {seed}: baseline config identity mismatch")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"seed {seed}: missing baseline checkpoint {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("config") != baseline_cfg:
        raise ValueError(f"seed {seed}: checkpoint config does not match saved baseline config")
    if int(payload.get("config", {}).get("seed", -1)) != seed or payload["config"].get("run_name") != expected_run:
        raise ValueError(f"seed {seed}: checkpoint belongs to a different baseline run")
    if int(payload.get("iteration", -1)) != int(selection.get("selected_update", -2)):
        raise ValueError(f"seed {seed}: checkpoint iteration does not match selection metadata")
    model = _baseline_architecture(baseline_cfg)
    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except Exception as exc:
        raise ValueError(f"seed {seed}: baseline state is incompatible with expected architecture") from exc
    model.eval()
    return {
        "seed": seed,
        "run_name": expected_run,
        "selected_iteration": int(payload["iteration"]),
        "config_sha256": _file_sha256(cfg_path),
        "checkpoint_sha256": _file_sha256(checkpoint_path),
        "checkpoint_embedded_config_sha256": _canonical_fingerprint(payload["config"]),
        "architecture_state_load_verified": True,
    }


def _sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _path_text(path: Path) -> str:
    path = Path(path)
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _read_yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a mapping in {path}")
    return value


def _run_name(seed: int, epsilon: float, policy: str) -> str:
    eps = f"{epsilon:.4f}".replace(".", "p")
    return f"seed_{seed}_eps_{eps}_{policy}"


def build_experiment_plan(stage9b_root: Path = STAGE9B) -> dict:
    """Validate Stage 9B data/checkpoints and construct all configs in memory.

    Only train/validation arrays are opened. ``test_paths.npz`` is deliberately
    not read or required during plan generation.
    """
    stage9b_root = Path(stage9b_root)
    base_cfg = _read_yaml(stage9b_root / "config.yaml")
    seeds = tuple(int(s) for s in base_cfg.get("seeds", ()))
    if seeds != EXPECTED_SEEDS:
        raise ValueError(f"Stage 9B seed list mismatch: expected {EXPECTED_SEEDS}, got {seeds}")
    if base_cfg.get("n_train_paths") != 2000 or base_cfg.get("n_val_paths") != 1000:
        raise ValueError("Stage 9B path counts do not match the approved experiment")
    if base_cfg.get("n_steps") != 30 or base_cfg.get("n_substeps") != 16:
        raise ValueError("Stage 9B date/substep settings do not match the approved experiment")

    run_configs = []
    seed_records = []
    for seed in seeds:
        seed_dir = stage9b_root / f"seed_{seed}"
        data_path = seed_dir / "train_validation_paths.npz"
        fp_path = seed_dir / "data_fingerprints.json"
        if not data_path.is_file() or not fp_path.is_file():
            raise FileNotFoundError(f"missing Stage 9B train/validation artifacts for seed {seed}")
        fingerprints = json.loads(fp_path.read_text(encoding="utf-8"))
        # Open only the train/validation archive. The test archive is never
        # accessed by plan creation or any training helper.
        with np.load(data_path, allow_pickle=False) as paths:
            required = {"S_train", "V_train", "S_val", "V_val"}
            if not required.issubset(paths.files):
                raise ValueError(f"seed {seed} training archive is incomplete")
            expected_shapes = {
                "S_train": (2000, 31, 2), "V_train": (2000, 31),
                "S_val": (1000, 31, 2), "V_val": (1000, 31),
            }
            for key, shape in expected_shapes.items():
                array = paths[key]
                if array.shape != shape:
                    raise ValueError(f"seed {seed} {key} has shape {array.shape}; expected {shape}")
                fp_key = "train" if key.endswith("train") else "validation"
                if _sha256(array) != fingerprints[fp_key]["S" if key.startswith("S_") else "V"]:
                    raise ValueError(f"seed {seed} {key} fingerprint mismatch")

        baseline_dir = seed_dir / "A_baseline"
        baseline_cfg_path = baseline_dir / "config.yaml"
        baseline_selection_path = baseline_dir / "selection.json"
        if not baseline_cfg_path.is_file() or not baseline_selection_path.is_file():
            raise FileNotFoundError(f"missing Stage 9B baseline configuration/selection for seed {seed}")
        baseline_cfg = _read_yaml(baseline_cfg_path)
        baseline_selection = json.loads(baseline_selection_path.read_text(encoding="utf-8"))
        baseline_ckpt = stage9b_root / "checkpoints" / baseline_cfg["run_name"] / "best.pt"
        baseline_verification = _verify_baseline(seed, baseline_cfg, baseline_cfg_path,
                                                 baseline_ckpt, baseline_selection)
        seed_meta_path = baseline_dir / "seeds.json"
        seed_meta = json.loads(seed_meta_path.read_text(encoding="utf-8"))
        if int(seed_meta["root_seed"]) != seed:
            raise ValueError(f"seed {seed}: seed metadata mismatch")
        seed_records.append({
            "seed": seed,
            "train_validation_archive": _path_text(data_path),
            "train_validation_fingerprints": {
                "train": fingerprints["train"], "validation": fingerprints["validation"]
            },
            "split_seed_metadata": seed_meta,
            "baseline_checkpoint": _path_text(baseline_ckpt),
            "baseline_selected_iteration": int(baseline_selection["selected_update"]),
            "baseline_selection_criterion": baseline_selection["criterion"],
            "baseline_verification": baseline_verification,
            # Retain paths for post-training evaluation but do not open the file.
            "test_archive_path": _path_text(seed_dir / "test_paths.npz"),
            "test_data_opened_during_plan": False,
        })

        for epsilon in TARGET_EPSILONS:
            for policy, reg in COST_POLICIES.items():
                run_name = _run_name(seed, epsilon, policy)
                cfg = {
                    **base_cfg,
                    "stage": "9D",
                    "run_name": run_name,
                    "seed": seed,
                    "cost_eps": epsilon,
                    "risk": "mse",
                    "position_reg": float(reg["position_reg"]),
                    "turnover_reg": float(reg["turnover_reg"]),
                    "regularization_scale": [1.0, 25.0],
                    "checkpoint_selection": "raw_validation_mse",
                    "record_batch_sequence_hash": True,
                    "lr_scheduler": None,
                    "grad_clip_norm": None,
                    "results_dir": str(OUT / "training_runs"),
                    "checkpoints_dir": str(OUT / "checkpoints"),
                    "checkpoint_snapshots_dir": None,
                    "source_train_validation_archive": _path_text(data_path),
                    "source_data_fingerprints": {
                        "train": fingerprints["train"], "validation": fingerprints["validation"]
                    },
                    "test_data_access_during_training": False,
                }
                run_configs.append({
                    "seed": seed,
                    "target_cost_eps": epsilon,
                    "policy": policy,
                    "run_name": run_name,
                    "position_reg": cfg["position_reg"],
                    "turnover_reg": cfg["turnover_reg"],
                    "train_validation_archive": _path_text(data_path),
                    "training_history_path": _path_text(OUT / "training_runs" / run_name / "history.json"),
                    "checkpoint_path": _path_text(OUT / "checkpoints" / run_name / "best.pt"),
                    "config": cfg,
                })
    names = [r["run_name"] for r in run_configs]
    ckpt_paths = [r["checkpoint_path"] for r in run_configs]
    history_paths = [r["training_history_path"] for r in run_configs]
    if len(names) != 30 or len(set(names)) != 30:
        raise RuntimeError("run names are not a unique set of 30")
    if len(set(ckpt_paths)) != 30 or len(set(history_paths)) != 30:
        raise RuntimeError("run output paths are not unique")
    return {
        "stage": "9D",
        "source": _path_text(stage9b_root),
        "output": _path_text(OUT),
        "seeds": list(seeds),
        "target_training_costs": list(TARGET_EPSILONS),
        "evaluation_costs": list(EVALUATION_EPSILONS),
        "cost_policies": COST_POLICIES,
        "new_training_run_count": len(run_configs),
        "baseline_policy": "reuse exact Stage 9B A_baseline checkpoints; no training",
        "baseline_evaluated_at_each_target_cost": True,
        "trained_policies_evaluated_at_each_target_cost": True,
        "training_config_invariants": {
            "n_train_paths": 2000, "n_val_paths": 1000, "n_test_paths": 2000,
            "n_steps": 30, "n_substeps": 16, "lr": 0.005, "batch_size": 256,
            "n_iters": 500, "eval_every": 10, "optimizer": "Adam",
            "normalization": "layernorm", "recurrent_scale": [1.0, 25.0],
            "output_scale": [1.0, 25.0], "checkpoint_selection": "raw_validation_mse",
            "test_data_opened_before_selection_frozen": False,
        },
        "seeds": seed_records,
        "runs": run_configs,
    }


def _write_dry_run_plan(plan: dict, output_dir: Path = OUT) -> None:
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        allowed = {"run_configs", "experiment_plan.json", "dry_run_validation.json", "experiment_status.json"}
        unexpected = {p.name for p in output_dir.iterdir()} - allowed
        if unexpected:
            raise FileExistsError(f"refusing to replace Stage 9D outputs: {sorted(unexpected)}")
        status_path = output_dir / "experiment_status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("state") != "planned":
                raise FileExistsError(f"cannot refresh plan once experiment state is {status.get('state')}")
        if (output_dir / "run_configs").exists():
            for run in plan["runs"]:
                path = output_dir / "run_configs" / f"{run['run_name']}.yaml"
                if path.exists() and _read_yaml(path) != run["config"]:
                    raise ValueError(f"existing run config differs from approved plan: {path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config_dir = output_dir / "run_configs"
    run_config_dir.mkdir(exist_ok=True)
    for run in plan["runs"]:
        path = run_config_dir / f"{run['run_name']}.yaml"
        if not path.exists():
            _atomic_bytes(path, yaml.safe_dump(run["config"], sort_keys=False).encode("utf-8"))
    _atomic_json(output_dir / "experiment_plan.json", plan)
    _atomic_json(output_dir / "dry_run_validation.json", {
        "dry_run_only": True,
        "new_training_runs_planned": len(plan["runs"]),
        "all_run_names_unique": len({r["run_name"] for r in plan["runs"]}) == 30,
        "all_checkpoint_paths_unique": len({r["checkpoint_path"] for r in plan["runs"]}) == 30,
        "all_history_paths_unique": len({r["training_history_path"] for r in plan["runs"]}) == 30,
        "all_baseline_checkpoints_exist": all((ROOT / s["baseline_checkpoint"]).is_file() for s in plan["seeds"]),
        "test_archive_loaded": False,
        "training_started": False,
        "existing_stage8_9_artifacts_modified": False,
        "baseline_checkpoints_verified": True,
    })
    _atomic_json(output_dir / "experiment_status.json", {
        "state": "planned", "phase": "planning", "updated_unix_time": time.time(),
        "training_started": False, "test_data_loaded": False,
    })


def _validate_existing_plan(plan: dict, output_dir: Path = OUT) -> None:
    """Require the exact approved plan; completed runs are validated on resume."""
    output_dir = Path(output_dir)
    stored = json.loads((output_dir / "experiment_plan.json").read_text(encoding="utf-8"))
    if stored != plan:
        raise RuntimeError("saved Stage 9D plan differs from current source configuration")
    status_path = output_dir / "experiment_status.json"
    if not status_path.is_file():
        raise RuntimeError("missing Stage 9D lifecycle status; rerun --dry-run before execution")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("state") == "reporting_completed":
        raise FileExistsError("Stage 9D experiment is complete; refusing to overwrite completed outputs")
    for run in plan["runs"]:
        path = output_dir / "run_configs" / f"{run['run_name']}.yaml"
        if _read_yaml(path) != run["config"]:
            raise RuntimeError(f"run config changed since dry run: {path}")


def _run_paths(run: dict, output_dir: Path = OUT) -> dict[str, Path]:
    name = run["run_name"]
    return {
        "checkpoint_dir": _resolve_path(run["checkpoint_path"]).parent,
        "result_dir": _resolve_path(run["training_history_path"]).parent,
        "metadata_dir": Path(output_dir) / "runs" / name,
        "manifest": Path(output_dir) / "runs" / name / "run_manifest.json",
    }


def _validate_completed_run(run: dict, output_dir: Path = OUT) -> dict:
    paths = _run_paths(run, output_dir)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    if manifest.get("run_name") != run["run_name"] or manifest.get("config_sha256") != _canonical_fingerprint(run["config"]):
        raise RuntimeError(f"completed run manifest identity/config mismatch: {run['run_name']}")
    checkpoint = _resolve_path(run["checkpoint_path"])
    history = _resolve_path(run["training_history_path"])
    run_history = paths["metadata_dir"] / "training_history.json"
    checkpoint_metadata = paths["metadata_dir"] / "checkpoint_metadata.json"
    saved_config = paths["result_dir"] / "config.json"
    required = (checkpoint, history, run_history, checkpoint_metadata, saved_config)
    if any(not path.is_file() for path in required):
        raise RuntimeError(f"completed run is missing checkpoint/history: {run['run_name']}")
    hashes = {
        "checkpoint_sha256": _file_sha256(checkpoint),
        "history_sha256": _file_sha256(history),
        "run_history_sha256": _file_sha256(run_history),
        "checkpoint_metadata_sha256": _file_sha256(checkpoint_metadata),
        "saved_config_sha256": _file_sha256(saved_config),
    }
    if any(manifest.get(name) != value for name, value in hashes.items()):
        raise RuntimeError(f"completed run artifact fingerprint mismatch: {run['run_name']}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("config") != run["config"] or int(payload["iteration"]) != int(manifest["selected_iteration"]):
        raise RuntimeError(f"completed run checkpoint metadata mismatch: {run['run_name']}")
    return manifest


def _quarantine_incomplete_run(run: dict, output_dir: Path = OUT) -> None:
    paths = _run_paths(run, output_dir)
    existing = [(key, paths[key]) for key in ("checkpoint_dir", "result_dir", "metadata_dir") if paths[key].exists()]
    if not existing:
        return
    attempt = Path(output_dir) / "failed_attempts" / run["run_name"] / uuid.uuid4().hex
    attempt.mkdir(parents=True, exist_ok=False)
    for key, source in existing:
        destination = attempt / key
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
    print(f"Archived incomplete attempt for {run['run_name']} under {attempt}; retrying this run only.", flush=True)


def _completed_record(manifest: dict) -> dict:
    return {k: manifest[k] for k in (
        "run_name", "criterion", "selected_iteration", "selected_raw_validation_net_mse",
        "regularized_validation_objective_at_selected", "final_iteration",
        "final_raw_validation_net_mse", "test_data_used", "batch_sequence_sha256",
    )}


def _load_train_validation(run: dict):
    path = _resolve_path(run["train_validation_archive"])
    cfg = run["config"]
    with np.load(path, allow_pickle=False) as z:
        S_train = z["S_train"].copy(); V_train = z["V_train"].copy()
        S_val = z["S_val"].copy(); V_val = z["V_val"].copy()
    for key, value in (("S_train", S_train), ("V_train", V_train), ("S_val", S_val), ("V_val", V_val)):
        group = "train" if key.endswith("train") else "validation"
        name = "S" if key.startswith("S_") else "V"
        if _sha256(value) != cfg["source_data_fingerprints"][group][name]:
            raise RuntimeError(f"{path}: fingerprint mismatch for {key}")
    heston = cfg["heston"]
    features_train = make_features_heston(torch.as_tensor(S_train, dtype=torch.float32),
                                          torch.as_tensor(V_train, dtype=torch.float32),
                                          cfg["s0"], heston["b"])
    features_val = make_features_heston(torch.as_tensor(S_val, dtype=torch.float32),
                                        torch.as_tensor(V_val, dtype=torch.float32),
                                        cfg["s0"], heston["b"])
    Z_train = torch.as_tensor(european_call(S_train[:, -1, 0], cfg["strike"]), dtype=torch.float32)
    Z_val = torch.as_tensor(european_call(S_val[:, -1, 0], cfg["strike"]), dtype=torch.float32)
    return (torch.as_tensor(S_train, dtype=torch.float32), features_train, Z_train,
            torch.as_tensor(S_val, dtype=torch.float32), features_val, Z_val)


def _new_model(cfg: dict) -> DeepHedge:
    torch.manual_seed(int(cfg["seed"]))
    return DeepHedge(
        int(cfg["n_steps"]), 2, 2, recurrent=True,
        output_scale=tuple(cfg["output_scale"]),
        recurrent_scale=tuple(cfg["recurrent_scale"]),
        normalization=cfg["normalization"],
    )


def train_all(plan: dict) -> list[dict]:
    """Run missing training jobs and reuse fingerprint-verified completed runs."""
    torch.set_num_threads(1)
    completed = []
    total = len(plan["runs"])
    for index, run in enumerate(plan["runs"], start=1):
        paths = _run_paths(run)
        if paths["manifest"].is_file():
            manifest = _validate_completed_run(run)
            completed.append(_completed_record(manifest))
            print(f"Reusing verified {index}/{total}: {run['run_name']}", flush=True)
            continue
        _quarantine_incomplete_run(run)
        cfg = run["config"]
        data = _load_train_validation(run)
        model = _new_model(cfg)
        best_model, _, history = train(model, *data[:3], *data[3:], cfg)
        selection = {
            "criterion": "minimum raw full-pool validation net MSE",
            "selected_iteration": int(history["selected_checkpoint_iteration"]),
            "selected_raw_validation_net_mse": float(history["best_checkpoint_selection_value"]),
            "regularized_validation_objective_at_selected": float(history["best_val_objective"]),
            "final_iteration": int(cfg["n_iters"]),
            "final_raw_validation_net_mse": float(history["val_base_objective"][-1]),
            "test_data_used": False,
        }
        ckpt_path = _resolve_path(run["checkpoint_path"])
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if int(payload["iteration"]) != selection["selected_iteration"]:
            raise RuntimeError(f"selected checkpoint iteration mismatch: {run['run_name']}")
        clone = _new_model(cfg)
        load_checkpoint(ckpt_path, clone)
        torch.testing.assert_close(best_model(data[4][:64]), clone(data[4][:64]), rtol=0, atol=0)
        run_dir = paths["metadata_dir"]
        run_dir.mkdir(parents=True, exist_ok=False)
        _atomic_json(run_dir / "training_history.json", history)
        _atomic_json(run_dir / "checkpoint_metadata.json", {
            **selection, "checkpoint_path": run["checkpoint_path"],
            "checkpoint_round_trip_exact": True,
            "batch_sequence_sha256": history["batch_sequence_sha256"],
        })
        checkpoint = _resolve_path(run["checkpoint_path"])
        history_path = _resolve_path(run["training_history_path"])
        manifest = {
            "run_name": run["run_name"], "config_sha256": _canonical_fingerprint(cfg),
            "checkpoint_sha256": _file_sha256(checkpoint), "history_sha256": _file_sha256(history_path),
            "run_history_sha256": _file_sha256(run_dir / "training_history.json"),
            "checkpoint_metadata_sha256": _file_sha256(run_dir / "checkpoint_metadata.json"),
            "saved_config_sha256": _file_sha256(paths["result_dir"] / "config.json"),
            **selection, "batch_sequence_sha256": history["batch_sequence_sha256"],
        }
        _atomic_json(paths["manifest"], manifest)
        _validate_completed_run(run)
        completed.append(_completed_record(manifest))
        print(f"Trained {index}/{total}: {run['run_name']} selected={selection['selected_iteration']}", flush=True)
    if len(completed) != 30:
        raise RuntimeError(f"expected 30 completed training runs, found {len(completed)}")
    # Selection is frozen before any evaluation function accesses test data.
    expected = {r["run_name"] for r in plan["runs"]}
    if {r["run_name"] for r in completed} != expected:
        raise RuntimeError("completed run set differs from approved 30-run plan")
    for run in plan["runs"]:
        _validate_completed_run(run)
    _atomic_json(OUT / "all_training_checkpoints_frozen.json", {
        "all_30_checkpoints_frozen": True,
        "test_data_opened": False,
        "runs": completed,
    })
    return completed


def _metrics(S, delta, Z, p0: float, epsilon: float) -> tuple[dict, dict]:
    S64 = np.asarray(S, dtype=np.float64)
    d64 = np.asarray(delta, dtype=np.float64)
    previous = np.concatenate([np.zeros_like(d64[:, :1]), d64[:, :-1]], axis=1)
    trades = d64 - previous
    instrument_cost = epsilon * (S64[:, :-1, :] * np.abs(trades)).sum(axis=1)
    out = terminal_pnl_breakdown(
        torch.as_tensor(S64), torch.as_tensor(d64), torch.as_tensor(Z, dtype=torch.float64),
        float(p0), float(epsilon), liquidate_at_T=False,
    )
    net = out["pnl"].numpy()
    gross = net + out["costs"].numpy()
    costs = out["costs"].numpy()
    turnover = np.abs(trades).sum(axis=1)
    turnover_total = turnover.sum(axis=1)
    if not np.allclose(instrument_cost.sum(axis=1), costs, rtol=1e-10, atol=1e-10):
        raise RuntimeError("instrument transaction costs do not sum to portfolio accounting costs")
    if not np.allclose(turnover_total, out["turnover"].numpy(), rtol=1e-10, atol=1e-10):
        raise RuntimeError("instrument turnovers do not sum to portfolio accounting turnover")
    def distribution(x):
        return {"mean": float(np.mean(x)), "std": float(np.std(x, ddof=1)),
                "p50": float(np.quantile(x, .5)), "p95": float(np.quantile(x, .95)),
                "p99": float(np.quantile(x, .99)), "max": float(np.max(x))}
    se = float(np.std(net, ddof=1) / np.sqrt(net.size))
    metrics = {
        "gross_pnl_mean": float(gross.mean()), "gross_pnl_std": float(gross.std(ddof=1)),
        "gross_mse": float(np.mean(gross ** 2)),
        "mean_cost_per_path": float(costs.mean()), "cost_std_per_path": float(costs.std(ddof=1)),
        "stock_cost_per_path": float(instrument_cost[:, 0].mean()),
        "variance_swap_cost_per_path": float(instrument_cost[:, 1].mean()),
        "cost_distribution": distribution(costs),
        "net_pnl_mean": float(net.mean()), "net_pnl_se": se,
        "net_pnl_ci95": [float(net.mean() - 1.96 * se), float(net.mean() + 1.96 * se)],
        "net_pnl_std": float(net.std(ddof=1)), "net_mse": float(np.mean(net ** 2)),
        "cvar95_loss": float(empirical_cvar(torch.as_tensor(-net), .95)),
        "cvar99_loss": float(empirical_cvar(torch.as_tensor(-net), .99)),
        "turnover_stock_mean": float(turnover[:, 0].mean()),
        "turnover_variance_swap_mean": float(turnover[:, 1].mean()),
        "turnover_total_mean": float(turnover_total.mean()),
        "turnover_stock_distribution": distribution(turnover[:, 0]),
        "turnover_variance_swap_distribution": distribution(turnover[:, 1]),
        "turnover_total_distribution": distribution(turnover_total),
        "stock_holding_abs": {k: float(v) for k, v in zip(("p50", "p95", "max"),
                                 (np.quantile(np.abs(d64[:, :, 0]), .5), np.quantile(np.abs(d64[:, :, 0]), .95), np.abs(d64[:, :, 0]).max()))},
        "variance_swap_holding_abs": {k: float(v) for k, v in zip(("p50", "p95", "max"),
                                 (np.quantile(np.abs(d64[:, :, 1]), .5), np.quantile(np.abs(d64[:, :, 1]), .95), np.abs(d64[:, :, 1]).max()))},
        "stock_cost_distribution": distribution(instrument_cost[:, 0]),
        "variance_swap_cost_distribution": distribution(instrument_cost[:, 1]),
    }
    return metrics, {"gross_pnl": gross, "net_pnl": net, "cost": costs,
                     "stock_cost": instrument_cost[:, 0],
                     "variance_swap_cost": instrument_cost[:, 1],
                     "turnover_stock": turnover[:, 0],
                     "turnover_variance_swap": turnover[:, 1],
                     "turnover_total": turnover_total}


def _generalization_metrics(best_validation_mse: float, validation_mse_at_eval_cost: float,
                            test_mse: float) -> dict:
    gap = float(test_mse) - float(validation_mse_at_eval_cost)
    denominator = max(abs(float(validation_mse_at_eval_cost)), 1e-12)
    return {
        "best_raw_validation_net_mse": float(best_validation_mse),
        "validation_net_mse_at_evaluation_cost": float(validation_mse_at_eval_cost),
        "test_net_mse": float(test_mse),
        "absolute_validation_test_mse_gap": abs(gap),
        "relative_validation_test_mse_gap": gap / denominator,
        "relative_gap_denominator": "validation_net_mse_at_evaluation_cost (absolute value; minimum 1e-12)",
    }


def evaluate_after_training(plan: dict, completed: list[dict]) -> list[dict]:
    """Open independent test files only after all training selections are frozen."""
    frozen_path = OUT / "all_training_checkpoints_frozen.json"
    if len(completed) != 30 or not frozen_path.is_file():
        raise RuntimeError("test evaluation is gated until all 30 checkpoints are frozen")
    expected_names = {r["run_name"] for r in plan["runs"]}
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if (not frozen.get("all_30_checkpoints_frozen") or
            {r.get("run_name") for r in frozen.get("runs", [])} != expected_names):
        raise RuntimeError("frozen-checkpoint manifest does not match the approved run set")
    completed_by_name = {row["run_name"]: row for row in completed}
    if set(completed_by_name) != expected_names:
        raise RuntimeError("completed checkpoint records do not match the approved run set")
    for run in plan["runs"]:
        _validate_completed_run(run)
    results = []
    for seed_record in plan["seeds"]:
        seed = seed_record["seed"]
        test_path = _resolve_path(seed_record["test_archive_path"])
        fp_path = STAGE9B / f"seed_{seed}" / "data_fingerprints.json"
        fingerprints = json.loads(fp_path.read_text(encoding="utf-8"))
        with np.load(test_path, allow_pickle=False) as z:
            S = z["S_test"].copy(); V = z["V_test"].copy()
            Z = european_call(S[:, -1, 0], plan["runs"][0]["config"]["strike"])
        if _sha256(S) != fingerprints["test"]["S"] or _sha256(V) != fingerprints["test"]["V"]:
            raise RuntimeError(f"seed {seed}: Stage 9B test fingerprint mismatch")
        val_record = next(r for r in plan["runs"] if r["seed"] == seed)
        train_archive = _resolve_path(val_record["train_validation_archive"])
        with np.load(train_archive, allow_pickle=False) as z:
            S_val = z["S_val"].copy(); V_val = z["V_val"].copy()
        val_features = make_features_heston(torch.as_tensor(S_val, dtype=torch.float32),
                                            torch.as_tensor(V_val, dtype=torch.float32),
                                            val_record["config"]["s0"], val_record["config"]["heston"]["b"])
        Z_val = european_call(S_val[:, -1, 0], val_record["config"]["strike"])
        policies = []
        # Baseline checkpoint is frozen from Stage 9B and reused.
        baseline_meta = next(s for s in plan["seeds"] if s["seed"] == seed)
        baseline_cfg = _read_yaml(STAGE9B / f"seed_{seed}" / "A_baseline" / "config.yaml")
        baseline_selection = json.loads((STAGE9B / f"seed_{seed}" / "A_baseline" / "selection.json").read_text(encoding="utf-8"))
        baseline_model = _baseline_architecture(baseline_cfg)
        baseline_payload = load_checkpoint(_resolve_path(baseline_meta["baseline_checkpoint"]), baseline_model)
        if int(baseline_payload["iteration"]) != int(baseline_selection["selected_update"]):
            raise RuntimeError(f"seed {seed}: baseline checkpoint iteration mismatch")
        features = make_features_heston(torch.as_tensor(S, dtype=torch.float32),
                                        torch.as_tensor(V, dtype=torch.float32),
                                        plan["runs"][0]["config"]["s0"], plan["runs"][0]["config"]["heston"]["b"])
        baseline_model.eval()
        with torch.no_grad():
            d = np.concatenate([baseline_model(features[i:i + 512]).numpy() for i in range(0, len(S), 512)])
            d_val = baseline_model(val_features).numpy()
        baseline_selection = json.loads((STAGE9B / f"seed_{seed}" / "A_baseline" / "selection.json").read_text(encoding="utf-8"))
        policies.append({"name": "frictionless_baseline", "target_training_epsilon": 0.0,
                         "turnover_reg": 0.0, "delta": d,
                         "delta_val": d_val,
                         "selected_iteration": int(baseline_payload["iteration"]),
                         "best_raw_validation_net_mse": float(baseline_selection["selected_raw_validation_mse"])})

        for run in (r for r in plan["runs"] if r["seed"] == seed):
            cfg = run["config"]
            model = _new_model(cfg)
            load_checkpoint(_resolve_path(run["checkpoint_path"]), model)
            model.eval()
            with torch.no_grad():
                d = np.concatenate([model(features[i:i + 512]).numpy() for i in range(0, len(S), 512)])
                d_val = model(val_features).numpy()
            selected = completed_by_name[run["run_name"]]
            policies.append({"name": run["policy"], "target_training_epsilon": run["target_cost_eps"],
                             "turnover_reg": run["turnover_reg"], "delta": d, "delta_val": d_val,
                             "selected_iteration": selected["selected_iteration"],
                             "best_raw_validation_net_mse": selected["selected_raw_validation_net_mse"]})

        for policy in policies:
            for epsilon in EVALUATION_EPSILONS:
                metrics, arrays = _metrics(S, policy["delta"], Z,
                                           plan["runs"][0]["config"]["p0"], epsilon)
                val_pnl = terminal_pnl_breakdown(
                    torch.as_tensor(S_val, dtype=torch.float64),
                    torch.as_tensor(policy["delta_val"], dtype=torch.float64),
                    torch.as_tensor(Z_val, dtype=torch.float64),
                    float(plan["runs"][0]["config"]["p0"]), float(epsilon),
                    liquidate_at_T=False,
                )["pnl"].numpy()
                validation_mse = float(np.mean(val_pnl ** 2))
                test_mse = float(metrics["net_mse"])
                metrics.update(_generalization_metrics(policy["best_raw_validation_net_mse"],
                                                       validation_mse, test_mse))
                results.append({"seed": seed, "policy": policy["name"],
                                "target_training_epsilon": policy["target_training_epsilon"],
                                "evaluation_epsilon": epsilon,
                                "turnover_reg": policy["turnover_reg"],
                                "selected_iteration": policy["selected_iteration"],
                                "best_raw_validation_net_mse": policy["best_raw_validation_net_mse"],
                                "metrics": metrics, "arrays": arrays})
    return results


def _save_evaluation(results: list[dict], plan: dict, output_dir: Path) -> None:
    """Persist scalar metrics and paired pathwise test comparisons."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    metric_rows = []
    arrays = {}
    keyed = {}
    for row in results:
        seed = row["seed"]
        policy = row["policy"]
        eps = row["evaluation_epsilon"]
        key = f"seed_{seed}_{policy}_target_{row['target_training_epsilon']:g}_eval_{eps:g}"
        arrays[f"{key}_gross_pnl"] = row["arrays"]["gross_pnl"]
        arrays[f"{key}_net_pnl"] = row["arrays"]["net_pnl"]
        arrays[f"{key}_cost"] = row["arrays"]["cost"]
        for field in ("stock_cost", "variance_swap_cost", "turnover_stock",
                      "turnover_variance_swap", "turnover_total"):
            arrays[f"{key}_{field}"] = row["arrays"][field]
        metric_rows.append({k: v for k, v in row.items() if k != "arrays"})
        keyed[(seed, policy, eps)] = row["arrays"]
    paired = []
    for row in results:
        if row["policy"] == "frictionless_baseline":
            continue
        seed, eps = row["seed"], row["evaluation_epsilon"]
        base = keyed[(seed, "frictionless_baseline", eps)]["net_pnl"]
        net = row["arrays"]["net_pnl"]
        diff = net - base
        squared_diff = net ** 2 - base ** 2
        def summary(values):
            se = float(np.std(values, ddof=1) / np.sqrt(len(values)))
            mean = float(np.mean(values))
            return {"mean": mean, "path_level_se": se,
                    "ci95": [mean - 1.96 * se, mean + 1.96 * se]}
        paired.append({"seed": seed, "policy": row["policy"],
                       "target_training_epsilon": row["target_training_epsilon"],
                       "evaluation_epsilon": eps,
                       "net_pnl_difference_candidate_minus_baseline": summary(diff),
                       "net_mse_difference_candidate_minus_baseline": summary(squared_diff)})
    _atomic_json(output_dir / "evaluation_metrics.json", {
        "test_paths_loaded_after_all_training_checkpoints_frozen": True,
        "results": metric_rows,
    })
    _atomic_json(output_dir / "paired_test_comparisons.json", paired)
    npz_tmp = output_dir / f".test_pathwise_metrics.{uuid.uuid4().hex}.tmp.npz"
    np.savez_compressed(npz_tmp, **arrays)
    os.replace(npz_tmp, output_dir / "test_pathwise_metrics.npz")
    from io import StringIO
    csv_buffer = StringIO(newline="")
    if results:
        columns = ["seed", "policy", "target_training_epsilon", "evaluation_epsilon",
                   "turnover_reg", "selected_iteration", "best_raw_validation_net_mse"] + list(results[0]["metrics"].keys())
        writer = csv.DictWriter(csv_buffer, fieldnames=columns); writer.writeheader()
        for row in results:
            writer.writerow({**{k: row[k] for k in columns[:7]}, **row["metrics"]})
    _atomic_bytes(output_dir / "evaluation_metrics.csv", csv_buffer.getvalue().encode("utf-8"))

    aggregate = {}
    scalar_fields = ("gross_pnl_mean", "gross_pnl_std", "gross_mse", "mean_cost_per_path",
                     "net_pnl_mean", "net_pnl_std", "net_mse", "cvar95_loss", "cvar99_loss",
                     "turnover_stock_mean", "turnover_variance_swap_mean", "turnover_total_mean",
                     "best_raw_validation_net_mse", "validation_net_mse_at_evaluation_cost",
                     "absolute_validation_test_mse_gap", "relative_validation_test_mse_gap",
        "stock_cost_per_path", "variance_swap_cost_per_path")
    group_keys = sorted({(r["policy"], r["target_training_epsilon"], r["evaluation_epsilon"]) for r in results})
    for policy, target_eps, eval_eps in group_keys:
        subset = [r for r in results if (r["policy"], r["target_training_epsilon"], r["evaluation_epsilon"]) == (policy, target_eps, eval_eps)]
        metrics = {}
        for field in scalar_fields:
            vals = np.asarray([r["metrics"][field] for r in subset], dtype=float)
            metrics[field] = {"mean_across_seeds": float(vals.mean()),
                              "sd_across_seeds_ddof1": float(vals.std(ddof=1))}
        aggregate[f"{policy}_target_{target_eps:g}_eval_{eval_eps:g}"] = metrics
    _atomic_json(output_dir / "aggregate_evaluation_metrics.json", aggregate)
    required = ("evaluation_metrics.json", "evaluation_metrics.csv", "paired_test_comparisons.json",
                "test_pathwise_metrics.npz", "aggregate_evaluation_metrics.json")
    if any(not (output_dir / name).is_file() or (output_dir / name).stat().st_size == 0 for name in required):
        raise RuntimeError("Stage 9D evaluation/report output verification failed")
    _atomic_json(output_dir / "evaluation_manifest.json", {
        "evaluation_rows": len(metric_rows), "paired_comparison_rows": len(paired),
        "files": {name: _file_sha256(output_dir / name) for name in required},
        "test_paths_used_after_checkpoints_frozen": True,
    })


def _verify_evaluation_directory(directory: Path) -> dict:
    manifest_path = directory / "evaluation_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"evaluation directory lacks completion manifest: {directory}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected_hash in manifest.get("files", {}).items():
        path = directory / name
        if not path.is_file() or _file_sha256(path) != expected_hash:
            raise RuntimeError(f"evaluation output missing or changed: {path}")
    metrics = json.loads((directory / "evaluation_metrics.json").read_text(encoding="utf-8"))
    if len(metrics.get("results", [])) != 105 or manifest.get("evaluation_rows") != 105:
        raise RuntimeError("evaluation result set is incomplete; expected 105 policy/seed/cost rows")
    paired = json.loads((directory / "paired_test_comparisons.json").read_text(encoding="utf-8"))
    if len(paired) != 90 or manifest.get("paired_comparison_rows") != 90:
        raise RuntimeError("paired evaluation result set is incomplete; expected 90 comparisons")
    return manifest


def _complete_report(plan: dict, directory: Path) -> None:
    manifest = _verify_evaluation_directory(directory)
    metrics = json.loads((directory / "evaluation_metrics.json").read_text(encoding="utf-8"))
    paired = json.loads((directory / "paired_test_comparisons.json").read_text(encoding="utf-8"))
    aggregate = json.loads((directory / "aggregate_evaluation_metrics.json").read_text(encoding="utf-8"))
    report_path = directory / "report.md"
    _write_report(plan, metrics["results"], paired, aggregate, report_path)
    if not report_path.is_file() or report_path.stat().st_size == 0:
        raise RuntimeError("Stage 9D report was not written")
    manifest["report_sha256"] = _file_sha256(report_path)
    manifest["report_written"] = True
    _atomic_json(directory / "evaluation_manifest.json", manifest)
    if _file_sha256(report_path) != manifest["report_sha256"]:
        raise RuntimeError("Stage 9D report fingerprint check failed")


def _load_frozen_completed(plan: dict) -> list[dict]:
    frozen_path = OUT / "all_training_checkpoints_frozen.json"
    if not frozen_path.is_file():
        raise FileNotFoundError("frozen-checkpoint manifest is missing")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    expected = {run["run_name"] for run in plan["runs"]}
    if not frozen.get("all_30_checkpoints_frozen") or {r.get("run_name") for r in frozen.get("runs", [])} != expected:
        raise RuntimeError("frozen-checkpoint manifest does not contain exactly the approved 30 runs")
    completed = []
    for run in plan["runs"]:
        completed.append(_completed_record(_validate_completed_run(run)))
    return completed


def _run_experiment(plan: dict) -> None:
    status = json.loads(RUN_STATUS.read_text(encoding="utf-8"))
    if status.get("state") == "reporting_completed":
        raise FileExistsError("Stage 9D experiment is already complete; outputs are protected")

    frozen_path = OUT / "all_training_checkpoints_frozen.json"
    if frozen_path.is_file():
        # Recovery path: validate and reuse every checkpoint; never retrain after freeze.
        completed = _load_frozen_completed(plan)
    else:
        _set_status("training_in_progress", phase="training")
        try:
            completed = train_all(plan)
        except Exception as exc:
            _set_status("failed", phase="training", detail=f"{type(exc).__name__}: {exc}")
            raise
    _set_status("all_checkpoints_frozen", phase="training")

    if EVALUATION_DIR.exists():
        # A directory is accepted only if its manifest and all output hashes verify.
        _verify_evaluation_directory(EVALUATION_DIR)
        _set_status("evaluation_completed", phase="evaluation")
    else:
        _set_status("evaluation_in_progress", phase="evaluation")
        attempt = OUT / "evaluation_attempts" / uuid.uuid4().hex
        try:
            results = evaluate_after_training(plan, completed)
            _save_evaluation(results, plan, attempt)
            _verify_evaluation_directory(attempt)
            EVALUATION_DIR.parent.mkdir(parents=True, exist_ok=True)
            if EVALUATION_DIR.exists():
                raise FileExistsError(f"evaluation output already exists: {EVALUATION_DIR}")
            os.replace(attempt, EVALUATION_DIR)
        except Exception as exc:
            _set_status("failed", phase="evaluation", detail=f"{type(exc).__name__}: {exc}")
            raise
        _set_status("evaluation_completed", phase="evaluation")

    evaluation_manifest = json.loads((EVALUATION_DIR / "evaluation_manifest.json").read_text(encoding="utf-8"))
    if evaluation_manifest.get("report_written"):
        report = EVALUATION_DIR / "report.md"
        if not report.is_file() or _file_sha256(report) != evaluation_manifest.get("report_sha256"):
            raise RuntimeError("completed report is missing or its fingerprint differs")
    else:
        _set_status("reporting_in_progress", phase="reporting")
        try:
            _complete_report(plan, EVALUATION_DIR)
        except Exception as exc:
            _set_status("failed", phase="reporting", detail=f"{type(exc).__name__}: {exc}")
            raise
    _set_status("reporting_completed", phase="reporting")


def _write_report(plan: dict, rows: list[dict], paired: list[dict], aggregate: dict, path: Path) -> None:
    lines = [
        "# Stage 9D Cost-Aware Deep Hedging Results", "",
        "## Experimental setup", "",
        f"Seeds: {', '.join(str(s['seed']) for s in plan['seeds'])}. Training paths: 2,000; validation paths: 1,000; test paths: 2,000 per seed. ",
        "30 dates, 16 simulator substeps, CPU, Adam (lr 0.005), batch 256, 500 updates, validation every 10 updates. ",
        "LayerNorm, recurrent/output scales [1, 25], exact Stage 9B paths and baseline checkpoints. No test data is used for training or selection. ",
        "Target training costs are 0.0005, 0.001, 0.0025; the unregularized and turnover-regularized policies use turnover coefficients 0 and 0.01. ",
        "All evaluation uses the existing accounting with maturity liquidation disabled.", "",
        "## Five-seed aggregate results", "",
        "Values below are mean (standard deviation) across the five seeds; they do not claim statistical significance.", "",
        "| Policy | Training cost | Evaluation cost | Net MSE | CVaR95 loss | CVaR99 loss | Total cost | Stock cost | Swap cost | Stock turnover | Swap turnover | Total turnover | Abs. MSE gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, values in sorted(aggregate.items()):
        def fmt(name):
            item = values[name]
            return f"{item['mean_across_seeds']:.6g} ({item['sd_across_seeds_ddof1']:.4g})"
        # Keys encode policy and both epsilons; append their aggregate metrics.
        bits = key.rsplit("_target_", 1)
        policy = bits[0]
        target, ev = bits[1].split("_eval_", 1)
        lines.append(f"| {policy} | {target} | {ev} | {fmt('net_mse')} | {fmt('cvar95_loss')} | {fmt('cvar99_loss')} | {fmt('mean_cost_per_path')} | {fmt('stock_cost_per_path')} | {fmt('variance_swap_cost_per_path')} | {fmt('turnover_stock_mean')} | {fmt('turnover_variance_swap_mean')} | {fmt('turnover_total_mean')} | {fmt('absolute_validation_test_mse_gap')} |")
    lines += ["", "## Seed-level results and generalization", "",
              "Each record reports selected iteration, best raw validation net MSE, evaluation-cost validation net MSE, test net MSE, absolute gap, and signed relative gap. Relative gap is `(test MSE - validation MSE at evaluation cost) / max(abs(validation MSE at evaluation cost), 1e-12)`.", "",
              "| Seed | Policy | Train cost | Eval cost | Update | Best val MSE | Eval-cost val MSE | Test MSE | CVaR95 | CVaR99 | Total cost | Stock cost | Swap cost | Stock turnover | Swap turnover | Total turnover | Abs. gap | Relative gap |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        m = row["metrics"]
        lines.append(f"| {row['seed']} | {row['policy']} | {row['target_training_epsilon']:g} | {row['evaluation_epsilon']:g} | {row['selected_iteration']} | {m['best_raw_validation_net_mse']:.6g} | {m['validation_net_mse_at_evaluation_cost']:.6g} | {m['test_net_mse']:.6g} | {m['cvar95_loss']:.6g} | {m['cvar99_loss']:.6g} | {m['mean_cost_per_path']:.6g} | {m['stock_cost_per_path']:.6g} | {m['variance_swap_cost_per_path']:.6g} | {m['turnover_stock_mean']:.6g} | {m['turnover_variance_swap_mean']:.6g} | {m['turnover_total_mean']:.6g} | {m['absolute_validation_test_mse_gap']:.6g} | {m['relative_validation_test_mse_gap']:.4g} |")
    lines += ["", "## Paired net-MSE differences", "",
              "Candidate minus the frictionless baseline on the same seed-specific test paths; uncertainty intervals are path-level Monte Carlo intervals, not seed-level intervals.", "",
              "| Seed | Policy | Train ε | Eval ε | Paired Δ net MSE | Path-level 95% CI |",
              "|---:|---|---:|---:|---:|---:|"]
    for item in paired:
        summary = item["net_mse_difference_candidate_minus_baseline"]
        lines.append(f"| {item['seed']} | {item['policy']} | {item['target_training_epsilon']:g} | {item['evaluation_epsilon']:g} | {summary['mean']:.6g} | [{summary['ci95'][0]:.6g}, {summary['ci95'][1]:.6g}] |")
    lines += ["", "## Limitations and interpretation", "",
              "This compares fixed trained policies and does not establish optimality. Cost-aware policies are selected using validation net MSE at their training cost. Other evaluation-cost validation MSEs are diagnostic only. Five seeds are insufficient for strong claims of statistical significance; path-level intervals do not represent seed-to-seed uncertainty. The experiment uses the finite saved Stage 9B path pools and does not vary simulator or accounting assumptions.", ""]
    _atomic_bytes(path, "\n".join(lines).encode("utf-8"))


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="validate datasets/configs and write the plan only")
    group.add_argument("--run", action="store_true", help="execute the saved 30-run plan; requires explicit approval")
    args = parser.parse_args(argv)
    plan = build_experiment_plan()
    if args.dry_run:
        _write_dry_run_plan(plan)
        print("Dry run complete: validated 30 configs; no training started and test paths were not loaded.")
        return
    _validate_existing_plan(plan)
    _run_experiment(plan)
    print(f"Stage 9D completed. Report: {EVALUATION_DIR / 'report.md'}")


if __name__ == "__main__":
    _main()
