"""Run the Stage 10 Heston market-parameter robustness evaluation.

``--preflight`` verifies the frozen Stage 9B/9D checkpoint inventory and
writes a plan without generating market paths. ``--run`` starts the evaluation;
it is intentionally a separate, explicit command because it generates the
calibration and test datasets.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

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
from deephedge.pricing.heston_greeks import heston_greeks
from deephedge.risk import empirical_cvar
from deephedge.simulators.heston import simulate_heston


ROOT = Path(__file__).resolve().parents[1]
STAGE9B = ROOT / "results/heston_stage9/phase_b_regularization"
STAGE9D = ROOT / "results/heston_stage9/phase_d_cost_aware_training"
OUT = ROOT / "results/heston_stage10/market_parameter_robustness"
HISTORICAL_PREFLIGHT_FILENAME = "preflight_plan.json"
LEGACY_PREFLIGHT_FILENAME = "preflight_plan_a5e8566.json"
LEGACY_PREFLIGHT_SHA_FILENAME = f"{LEGACY_PREFLIGHT_FILENAME}.sha256"
PREFLIGHT_FILENAME_PREFIX = "preflight_plan_"
PREFLIGHT_SCHEMA_VERSION = "deephedge.stage10.plan.v3"
SEEDS = (314159, 271828, 161803, 8675309, 20261130)
TRAINING_EPS = (0.0005, 0.001, 0.0025)
EVALUATION_EPS = TRAINING_EPS
SCENARIOS = (
    {"scenario_id": "baseline", "factor": "baseline", "rho": -0.70, "sigma": 2.00, "alpha": 1.00},
    {"scenario_id": "rho_lower", "factor": "rho", "rho": -0.85, "sigma": 2.00, "alpha": 1.00},
    {"scenario_id": "rho_higher", "factor": "rho", "rho": -0.55, "sigma": 2.00, "alpha": 1.00},
    {"scenario_id": "sigma_lower", "factor": "sigma", "rho": -0.70, "sigma": 1.50, "alpha": 1.00},
    {"scenario_id": "sigma_higher", "factor": "sigma", "rho": -0.70, "sigma": 2.50, "alpha": 1.00},
    {"scenario_id": "alpha_lower", "factor": "alpha", "rho": -0.70, "sigma": 2.00, "alpha": 0.50},
    {"scenario_id": "alpha_higher", "factor": "alpha", "rho": -0.70, "sigma": 2.00, "alpha": 2.00},
)
COMMON = {"b": 0.04, "v0": 0.04, "s0": 100.0, "K": 100.0,
          "T": 30 / 365, "n_steps": 30, "n_substeps": 16,
          "integral_rule": "left", "rate": 0.0}
N_CALIBRATION = 20_000
N_TEST = 10_000
CALIBRATION_SEED_ROOT = 10_102_030
TEST_SEED_ROOT = 20_102_030
GRID = {"n_x": 41, "n_v": 25, "spacing": "piecewise",
        "transforms": ["raw", "asinh"], "method": "linear",
        "out_of_grid": "direct", "validation_states": 200}
FROZEN_MANIFEST = STAGE9D / "all_training_checkpoints_frozen.json"
STATUS_STATES = (
    "planned", "calibration_in_progress", "calibration_completed",
    "evaluation_in_progress", "evaluation_completed", "reporting_in_progress",
    "reporting_completed", "failed",
)
_ALLOWED_TRANSITIONS = {
    "planned": {"calibration_in_progress", "failed"},
    "calibration_in_progress": {"calibration_completed", "failed"},
    "calibration_completed": {"evaluation_in_progress", "failed"},
    "evaluation_in_progress": {"evaluation_completed", "failed"},
    "evaluation_completed": {"reporting_in_progress", "failed"},
    "reporting_in_progress": {"reporting_completed", "failed"},
    "reporting_completed": {"failed"}, "failed": set(),
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def array_fingerprint(array: np.ndarray) -> dict[str, Any]:
    contiguous = np.ascontiguousarray(array)
    return {"shape": list(contiguous.shape), "dtype": contiguous.dtype.str,
            "byte_order": contiguous.dtype.byteorder,
            "sha256": hashlib.sha256(contiguous.view(np.uint8)).hexdigest()}


def _atomic_json(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _atomic_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _git_revision(root: Path = ROOT) -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                              text=True).stdout.strip()
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=all")
    # Hash tracked diff plus the contents of all untracked source/test files.
    digest = hashlib.sha256(git("diff", "--binary", "HEAD").encode())
    if status:
        for line in status.splitlines():
            rel = line[3:].strip().strip('"')
            path = root / rel
            digest.update(rel.encode("utf-8", errors="replace"))
            if path.is_file():
                digest.update(path.read_bytes())
    return {"commit": commit, "worktree_clean": not bool(status),
            "status_porcelain": status, "worktree_diff_sha256": digest.hexdigest() if status else None}


def _code_revision(root: Path = ROOT) -> dict[str, str]:
    sources = (
        "scripts/run_heston_stage10_robustness.py",
        "src/deephedge/simulators/heston.py",
        "src/deephedge/pricing/heston_exact.py",
        "src/deephedge/pricing/heston_greeks.py",
        "src/deephedge/pricing/heston_fourier.py",
        "src/deephedge/benchmarks/heston_delta_grid.py",
        "src/deephedge/models/features.py",
        "src/deephedge/models/strategy.py",
        "src/deephedge/portfolio.py",
        "src/deephedge/payoffs.py",
        "src/deephedge/risk.py",
    )
    return {name: file_sha256(root / name) for name in sources}


def _model_from_config(cfg: dict) -> DeepHedge:
    return DeepHedge(int(cfg["n_steps"]), 2, 2, recurrent=True,
                     output_scale=tuple(cfg["output_scale"]),
                     recurrent_scale=tuple(cfg["recurrent_scale"]),
                     normalization=cfg["normalization"])


def _validate_config(cfg: dict, *, seed: int, target_eps: float,
                     turnover_reg: float, baseline: bool) -> None:
    expected_name = (f"seed_{seed}_A_baseline" if baseline else
                     _stage9d_run_name(seed, target_eps, "unregularized" if turnover_reg == 0 else "turnover_001"))
    checks = {
        "seed": seed, "run_name": expected_name, "n_steps": 30,
        "n_substeps": COMMON["n_substeps"], "integral_rule": COMMON["integral_rule"],
        "payoff": "call", "T": COMMON["T"],
        "normalization": "layernorm", "output_scale": [1.0, 25.0],
        "recurrent_scale": [1.0, 25.0], "risk": "mse",
    }
    for key, expected in checks.items():
        actual = cfg.get(key)
        if key in ("output_scale", "recurrent_scale"):
            actual = list(actual) if actual is not None else actual
        if actual != expected:
            raise ValueError(f"checkpoint config {key} mismatch: expected {expected!r}, got {actual!r}")
    if float(cfg.get("cost_eps", float("nan"))) != (0.0 if baseline else target_eps):
        raise ValueError("checkpoint transaction-cost assumption mismatch")
    if float(cfg.get("position_reg", float("nan"))) != 0.0:
        raise ValueError("unexpected position regularization in selected checkpoint")
    if float(cfg.get("turnover_reg", float("nan"))) != turnover_reg:
        raise ValueError("checkpoint turnover regularization mismatch")
    expected_heston = {"alpha": 1.0, "b": COMMON["b"], "rho": -0.7,
                       "sigma": 2.0, "v0": COMMON["v0"]}
    if cfg.get("heston") != expected_heston:
        raise ValueError("checkpoint Heston training parameters differ from the Stage 9 baseline")
    if float(cfg.get("s0", float("nan"))) != COMMON["s0"]:
        raise ValueError("checkpoint feature stock scale s0 differs from Stage 9 baseline")
    if float(cfg.get("strike", float("nan"))) != COMMON["K"]:
        raise ValueError("unexpected checkpoint strike")


def _stage9d_run_name(seed: int, eps: float, policy: str) -> str:
    return f"seed_{seed}_eps_{eps:.4f}".replace(".", "p") + f"_{policy}"


def verify_checkpoint(checkpoint_path: Path, config_path: Path, *, seed: int,
                      target_eps: float, turnover_reg: float, baseline: bool,
                      selected_iteration: int, expected_checkpoint_hash: str | None = None,
                      expected_config_hash: str | None = None,
                      expected_config_file_hash: str | None = None) -> dict[str, Any]:
    """Strictly verify one frozen checkpoint/config identity before use."""
    checkpoint_path, config_path = Path(checkpoint_path), Path(config_path)
    if not checkpoint_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"missing frozen checkpoint/config: {checkpoint_path}, {config_path}")
    checkpoint_bytes = checkpoint_path.read_bytes()
    config_bytes = config_path.read_bytes()
    checkpoint_hash = hashlib.sha256(checkpoint_bytes).hexdigest()
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    if expected_checkpoint_hash and checkpoint_hash != expected_checkpoint_hash:
        raise ValueError(f"checkpoint SHA-256 does not match frozen metadata: {checkpoint_path}")
    if expected_config_file_hash and config_hash != expected_config_file_hash:
        raise ValueError(f"configuration file SHA-256 does not match frozen metadata: {config_path}")
    cfg = yaml.safe_load(config_bytes.decode("utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"configuration is not a YAML mapping: {config_path}")
    config_canonical_hash = canonical_sha256(cfg)
    if expected_config_hash and config_canonical_hash != expected_config_hash:
        raise ValueError(f"canonical configuration SHA-256 does not match frozen metadata: {config_path}")
    _validate_config(cfg, seed=seed, target_eps=target_eps,
                     turnover_reg=turnover_reg, baseline=baseline)
    payload = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=False)
    if payload.get("config") != cfg:
        raise ValueError(f"checkpoint embedded configuration differs from {config_path}")
    if int(payload.get("iteration", -1)) != int(selected_iteration):
        raise ValueError(f"checkpoint selected iteration mismatch: {checkpoint_path}")
    model = _model_from_config(cfg)
    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except Exception as exc:
        raise ValueError(f"checkpoint architecture/state mismatch: {checkpoint_path}") from exc
    return {
        "seed": seed, "run_name": cfg["run_name"],
        "policy_id": "frictionless_baseline" if baseline else
            ("cost_unregularized" if turnover_reg == 0 else "cost_turnover_001"),
        "training_cost_eps": 0.0 if baseline else target_eps,
        "position_reg": 0.0, "turnover_reg": turnover_reg,
        "checkpoint_path": _relative(checkpoint_path), "checkpoint_sha256": checkpoint_hash,
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
        "configuration_path": _relative(config_path), "configuration_sha256": config_hash,
        "configuration_canonical_sha256": config_canonical_hash, "configuration": cfg,
        "selected_iteration": int(selected_iteration), "strict_state_load_verified": True,
    }


def _relative(path: Path, root: Path = ROOT) -> str:
    try:
        return str(Path(path).resolve().relative_to(root.resolve()))
    except ValueError:
        return str(Path(path).resolve())


def validate_checkpoint_inventory(root: Path = ROOT) -> list[dict[str, Any]]:
    """Validate all five Stage 9B and thirty Stage 9D frozen checkpoints."""
    root = Path(root)
    stage9b, stage9d = root / "results/heston_stage9/phase_b_regularization", root / "results/heston_stage9/phase_d_cost_aware_training"
    freeze_path = stage9d / "all_training_checkpoints_frozen.json"
    if not freeze_path.is_file():
        raise FileNotFoundError(f"missing Stage 9D checkpoint freeze manifest: {freeze_path}")
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    if not frozen.get("all_30_checkpoints_frozen"):
        raise ValueError("Stage 9D manifest does not attest that all 30 checkpoints are frozen")
    frozen_runs = {row.get("run_name"): row for row in frozen.get("runs", [])}
    if len(frozen_runs) != 30:
        raise ValueError("Stage 9D freeze manifest must contain exactly 30 unique runs")
    records = []
    stage9b_base_cfg = yaml.safe_load((stage9b / "config.yaml").read_text(encoding="utf-8"))
    for seed in SEEDS:
        base = stage9b / f"seed_{seed}" / "A_baseline"
        cfg_path = base / "config.yaml"
        selection_path = base / "selection.json"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        expected_baseline_cfg = {
            **stage9b_base_cfg, "run_name": f"seed_{seed}_A_baseline", "seed": seed,
            "position_reg": 0.0, "turnover_reg": 0.0,
            "regularization_scale": [1.0, 25.0],
            "checkpoint_selection": "raw_validation_mse", "record_batch_sequence_hash": True,
            "results_dir": str(stage9b / "training_runs"),
            "checkpoints_dir": str(stage9b / "checkpoints"),
            "checkpoint_snapshots_dir": None,
        }
        if cfg != expected_baseline_cfg:
            raise ValueError(f"Stage 9B baseline config differs from its saved experiment configuration: seed {seed}")
        if selection.get("test_used_for_selection") is not False:
            raise ValueError(f"Stage 9B baseline selection does not attest test isolation: seed {seed}")
        if selection.get("checkpoint_round_trip_outputs_exact") is not True:
            raise ValueError(f"Stage 9B baseline checkpoint round-trip was not verified: seed {seed}")
        history_path = base / "training_history.json"
        history = json.loads(history_path.read_text(encoding="utf-8"))
        history_selected_i = int(np.argmin(history["val_base_objective"]))
        history_selected_update = int(history["eval_iteration"][history_selected_i])
        if history.get("config") != cfg or history_selected_update != int(selection["selected_update"]):
            raise ValueError(f"Stage 9B baseline history/config does not support saved checkpoint selection: seed {seed}")
        if int(history.get("selected_checkpoint_iteration", -1)) != int(selection["selected_update"]):
            raise ValueError(f"Stage 9B history selected iteration mismatch: seed {seed}")
        ckpt_path = stage9b / "checkpoints" / cfg["run_name"] / "best.pt"
        baseline_record = verify_checkpoint(
            ckpt_path, cfg_path, seed=seed, target_eps=0., turnover_reg=0., baseline=True,
            selected_iteration=int(selection["selected_update"]),
            expected_config_hash=canonical_sha256(expected_baseline_cfg),
        )
        baseline_record["selection_record"] = {"path": _relative(selection_path),
                                                "sha256": file_sha256(selection_path),
                                                "criterion": selection.get("criterion"),
                                                "selected_raw_validation_mse": selection.get("selected_raw_validation_mse")}
        baseline_record["selection_record"].update({
            "training_history_path": _relative(history_path),
            "training_history_sha256": file_sha256(history_path),
            "training_history_selected_iteration": history_selected_update,
            "checkpoint_hash_available_in_historical_metadata": False,
            "source_kind": "stage9b_selection_and_history",
        })
        records.append(baseline_record)
        for eps in TRAINING_EPS:
            for policy, turnover_reg in (("unregularized", 0.), ("turnover_001", .01)):
                name = _stage9d_run_name(seed, eps, policy)
                run_manifest_path = stage9d / "runs" / name / "run_manifest.json"
                run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
                frozen_row = frozen_runs.get(name)
                if frozen_row is None or run_manifest.get("run_name") != name:
                    raise ValueError(f"Stage 9D run missing/mismatched in freeze records: {name}")
                cfg_path = stage9d / "run_configs" / f"{name}.yaml"
                ckpt_path = stage9d / "checkpoints" / name / "best.pt"
                cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
                if run_manifest.get("config_sha256") != canonical_sha256(cfg):
                    raise ValueError(f"Stage 9D canonical config hash mismatch: {name}")
                record = verify_checkpoint(
                    ckpt_path, cfg_path, seed=seed, target_eps=eps, turnover_reg=turnover_reg,
                    baseline=False, selected_iteration=int(run_manifest["selected_iteration"]),
                    expected_checkpoint_hash=run_manifest["checkpoint_sha256"],
                    expected_config_hash=run_manifest["config_sha256"],
                )
                if not run_manifest.get("saved_config_sha256"):
                    raise ValueError(f"Stage 9D run manifest lacks saved-config digest: {name}")
                saved_config_path = stage9d / "training_runs" / name / "config.json"
                if not saved_config_path.is_file() or file_sha256(saved_config_path) != run_manifest["saved_config_sha256"]:
                    raise ValueError(f"Stage 9D saved config file hash mismatch: {name}")
                if json.loads(saved_config_path.read_text(encoding="utf-8")) != cfg:
                    raise ValueError(f"Stage 9D saved config content differs from run config: {name}")
                if int(frozen_row.get("selected_iteration", -1)) != record["selected_iteration"]:
                    raise ValueError(f"freeze manifest selected iteration mismatch: {name}")
                if frozen_row.get("selected_raw_validation_net_mse") != run_manifest.get("selected_raw_validation_net_mse"):
                    raise ValueError(f"freeze manifest validation score mismatch: {name}")
                optional_checkpoint_hash = frozen_row.get("checkpoint_sha256")
                if optional_checkpoint_hash and optional_checkpoint_hash != record["checkpoint_sha256"]:
                    raise ValueError(f"freeze manifest checkpoint hash mismatch: {name}")
                optional_config_hash = frozen_row.get("config_sha256") or frozen_row.get("configuration_sha256")
                if optional_config_hash and optional_config_hash != record["configuration_canonical_sha256"]:
                    raise ValueError(f"freeze manifest config hash mismatch: {name}")
                record["selection_record"] = {
                    "run_manifest_path": _relative(run_manifest_path),
                    "run_manifest_sha256": file_sha256(run_manifest_path),
                    "freeze_manifest_path": _relative(freeze_path),
                    "freeze_manifest_sha256": file_sha256(freeze_path),
                    "criterion": run_manifest.get("criterion"),
                    "selected_raw_validation_net_mse": run_manifest.get("selected_raw_validation_net_mse"),
                    "expected_run_manifest_checkpoint_sha256": run_manifest["checkpoint_sha256"],
                    "expected_run_manifest_configuration_canonical_sha256": run_manifest["config_sha256"],
                    "saved_config_sha256": run_manifest["saved_config_sha256"],
                    "source_kind": "stage9d_run_and_freeze_manifests",
                }
                records.append(record)
    if len(records) != 35:
        raise RuntimeError(f"expected 35 verified checkpoints, got {len(records)}")
    return records


def _record_path(value: str, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def _verify_checkpoint_selection_lineage(record: dict, root: Path) -> None:
    """Recheck Stage 9B/9D selection records against the current inventory."""
    selection = record.get("selection_record", {})
    source_kind = selection.get("source_kind")
    if source_kind == "stage9d_run_and_freeze_manifests":
        run_path = _record_path(selection["run_manifest_path"], root)
        freeze_path = _record_path(selection["freeze_manifest_path"], root)
        run_bytes, freeze_bytes = run_path.read_bytes(), freeze_path.read_bytes()
        if hashlib.sha256(run_bytes).hexdigest() != selection["run_manifest_sha256"]:
            raise ValueError(f"Stage 9D run manifest changed since inventory: {run_path}")
        if hashlib.sha256(freeze_bytes).hexdigest() != selection["freeze_manifest_sha256"]:
            raise ValueError(f"Stage 9D freeze manifest changed since inventory: {freeze_path}")
        run_manifest = json.loads(run_bytes)
        frozen = json.loads(freeze_bytes)
        if run_manifest.get("run_name") != record["run_name"]:
            raise ValueError("Stage 9D run manifest identity changed")
        if "selected_iteration" not in run_manifest:
            raise ValueError("Stage 9D run manifest lacks required selected_iteration")
        if int(run_manifest["selected_iteration"]) != int(record["selected_iteration"]):
            raise ValueError("Stage 9D run-manifest selected iteration differs from Stage 10 inventory")
        if run_manifest.get("checkpoint_sha256") != record["checkpoint_sha256"]:
            raise ValueError("Stage 9D run-manifest checkpoint hash differs from Stage 10 inventory")
        if run_manifest.get("checkpoint_sha256") != selection.get("expected_run_manifest_checkpoint_sha256"):
            raise ValueError("Stage 9D run-manifest checkpoint hash differs from recorded lineage")
        if run_manifest.get("config_sha256") != record["configuration_canonical_sha256"]:
            raise ValueError("Stage 9D run-manifest config hash differs from Stage 10 inventory")
        if run_manifest.get("config_sha256") != selection.get("expected_run_manifest_configuration_canonical_sha256"):
            raise ValueError("Stage 9D run-manifest config hash differs from recorded lineage")
        frozen_rows = {row.get("run_name"): row for row in frozen.get("runs", [])}
        frozen_row = frozen_rows.get(record["run_name"])
        if not frozen.get("all_30_checkpoints_frozen") or frozen_row is None:
            raise ValueError("Stage 9D freeze manifest no longer contains this frozen run")
        if int(frozen_row.get("selected_iteration", -1)) != record["selected_iteration"]:
            raise ValueError("Stage 9D frozen selected iteration differs from Stage 10 inventory")
        if int(run_manifest["selected_iteration"]) != int(frozen_row["selected_iteration"]):
            raise ValueError("Stage 9D run-manifest selected iteration differs from freeze manifest")
        if frozen_row.get("selected_raw_validation_net_mse") != run_manifest.get("selected_raw_validation_net_mse"):
            raise ValueError("Stage 9D frozen validation selection differs from its run manifest")
        optional_hash = frozen_row.get("checkpoint_sha256")
        if optional_hash and optional_hash != record["checkpoint_sha256"]:
            raise ValueError("Stage 9D freeze checkpoint hash differs from the verified file")
        optional_cfg = frozen_row.get("config_sha256") or frozen_row.get("configuration_sha256")
        if optional_cfg and optional_cfg != record["configuration_canonical_sha256"]:
            raise ValueError("Stage 9D freeze config hash differs from the verified config")
        saved_cfg = root / "results/heston_stage9/phase_d_cost_aware_training/training_runs" / record["run_name"] / "config.json"
        saved_bytes = saved_cfg.read_bytes()
        if (run_manifest.get("saved_config_sha256") != selection["saved_config_sha256"]
                or hashlib.sha256(saved_bytes).hexdigest() != selection["saved_config_sha256"]):
            raise ValueError("Stage 9D saved config artifact changed since inventory")
        if json.loads(saved_bytes) != record["configuration"]:
            raise ValueError("Stage 9D saved config artifact differs from verified configuration")
        return

    if source_kind == "stage9b_selection_and_history":
        selection_path = _record_path(selection["path"], root)
        history_path = _record_path(selection["training_history_path"], root)
        selection_bytes, history_bytes = selection_path.read_bytes(), history_path.read_bytes()
        if hashlib.sha256(selection_bytes).hexdigest() != selection["sha256"]:
            raise ValueError(f"Stage 9B selection record changed since inventory: {selection_path}")
        if hashlib.sha256(history_bytes).hexdigest() != selection["training_history_sha256"]:
            raise ValueError(f"Stage 9B training history changed since inventory: {history_path}")
        selected = json.loads(selection_bytes)
        history = json.loads(history_bytes)
        best_index = int(np.argmin(history["val_base_objective"]))
        if int(selected.get("selected_update", -1)) != record["selected_iteration"]:
            raise ValueError("Stage 9B selection iteration differs from Stage 10 inventory")
        if int(history["eval_iteration"][best_index]) != record["selected_iteration"]:
            raise ValueError("Stage 9B history no longer supports the selected checkpoint")
        if int(history.get("selected_checkpoint_iteration", -1)) != record["selected_iteration"]:
            raise ValueError("Stage 9B history checkpoint iteration differs from inventory")
        if selected.get("test_used_for_selection") is not False or selected.get("checkpoint_round_trip_outputs_exact") is not True:
            raise ValueError("Stage 9B selection record no longer attests valid selection/restore")
        return
    raise ValueError(f"unsupported checkpoint selection provenance kind: {source_kind!r}")


def _load_policy_model(record: dict, *, root: Path = ROOT, manifest: dict | None = None,
                       manifest_path: Path | None = None, scenario_id: str | None = None,
                       lineage_verifier=None) -> tuple[DeepHedge, dict]:
    """Verify checkpoint/config bytes, then load weights from those exact bytes."""
    root = Path(root)
    checkpoint_path = _record_path(record["checkpoint_path"], root)
    config_path = _record_path(record["configuration_path"], root)
    checkpoint_bytes = checkpoint_path.read_bytes()
    config_bytes = config_path.read_bytes()
    checkpoint_sha = hashlib.sha256(checkpoint_bytes).hexdigest()
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    config = yaml.safe_load(config_bytes.decode("utf-8"))
    config_canonical_sha = canonical_sha256(config)
    if checkpoint_sha != record["checkpoint_sha256"] or len(checkpoint_bytes) != record["checkpoint_size_bytes"]:
        raise ValueError(f"checkpoint hash/size changed since Stage 10 inventory: {checkpoint_path}")
    if config_sha != record["configuration_sha256"]:
        raise ValueError(f"configuration file hash changed since Stage 10 inventory: {config_path}")
    if config_canonical_sha != record["configuration_canonical_sha256"]:
        raise ValueError(f"canonical config hash changed since Stage 10 inventory: {config_path}")
    if config != record["configuration"]:
        raise ValueError(f"configuration content changed since Stage 10 inventory: {config_path}")
    (lineage_verifier or _verify_checkpoint_selection_lineage)(record, root)
    verification = {
        "scenario_id": scenario_id, "seed": record["seed"], "run_name": record["run_name"],
        "checkpoint_path": record["checkpoint_path"], "checkpoint_sha256": checkpoint_sha,
        "checkpoint_size_bytes": len(checkpoint_bytes),
        "configuration_path": record["configuration_path"], "configuration_sha256": config_sha,
        "configuration_canonical_sha256": config_canonical_sha,
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "verified_bytes_ready_to_load",
    }
    if manifest is not None:
        manifest.setdefault("checkpoint_load_verifications", []).append(verification)
        if manifest_path is None:
            raise ValueError("manifest_path is required when recording checkpoint load verification")
        _atomic_json(manifest_path, manifest)

    # Deserialize the same immutable bytes that passed the hash checks above.
    payload = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=False)
    if payload.get("config") != config or int(payload.get("iteration", -1)) != int(record["selected_iteration"]):
        raise ValueError(f"checkpoint payload identity/iteration differs from inventory: {checkpoint_path}")
    model = _model_from_config(config)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    verification["status"] = "loaded"
    verification["loaded_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if manifest is not None:
        _atomic_json(manifest_path, manifest)
    return model, verification


def scenario_parameters(scenario: dict) -> dict[str, Any]:
    return {"scenario_id": scenario["scenario_id"], "factor": scenario["factor"],
            **COMMON, "heston": {"alpha": float(scenario["alpha"]), "b": COMMON["b"],
                                "rho": float(scenario["rho"]), "sigma": float(scenario["sigma"]),
                                "v0": COMMON["v0"]}, "payoff": "call"}


def _scenario_rng(root_seed: int, scenario_index: int, role: str) -> tuple[np.random.Generator, dict]:
    role_id = {"calibration": 0, "test": 1}[role]
    seq = np.random.SeedSequence([int(root_seed), int(scenario_index), role_id])
    return np.random.default_rng(seq), {"root_seed": int(root_seed), "scenario_index": scenario_index,
                                         "role": role, "role_id": role_id,
                                         "entropy": seq.entropy, "spawn_key": list(seq.spawn_key)}


def _simulate_dataset(params: dict, n_paths: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    h = params["heston"]
    return simulate_heston(n_paths=n_paths, n_steps=COMMON["n_steps"], T=COMMON["T"],
                           s0=COMMON["s0"], v0=h["v0"], alpha=h["alpha"], b=h["b"],
                           rho=h["rho"], sigma=h["sigma"], rng=rng,
                           integral_rule=COMMON["integral_rule"], n_substeps=COMMON["n_substeps"])


def _save_dataset(path: Path, data: dict[str, np.ndarray], *, scenario_id: str,
                  role: str, rng_metadata: dict) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return {"role": role, "scenario_id": scenario_id, "path": _relative(path),
            "file_sha256": file_sha256(path), "size_bytes": path.stat().st_size,
            "rng": rng_metadata,
            "arrays": {name: array_fingerprint(array) for name, array in data.items()},
            "n_paths": int(data["S"].shape[0]),
            "date_grid": (np.arange(data["S"].shape[1]) * COMMON["T"] / COMMON["n_steps"]).tolist()}


def _generate_and_persist_test_dataset(manifest: dict, *, scenario_id: str, params: dict,
                                       rng: np.random.Generator, rng_metadata: dict,
                                       path: Path, manifest_path: Path,
                                       simulation_fn=None, persistence_fn=None) -> tuple[dict, dict]:
    """Record actual test access before invoking generation; persist fingerprints after save."""
    if manifest["status"]["current"] != "evaluation_in_progress":
        raise ValueError("test data may only be generated during evaluation_in_progress")
    _verify_test_generation_prerequisites(manifest, manifest_path)
    simulation_fn = _simulate_dataset if simulation_fn is None else simulation_fn
    persistence_fn = _save_dataset if persistence_fn is None else persistence_fn
    manifest["status"]["test_data_accessed"] = True
    manifest["data_access_events"].append({"event": "test_data_generation_started",
        "scenario_id": scenario_id, "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rng": rng_metadata})
    _atomic_json(manifest_path, manifest)
    try:
        data = simulation_fn(params, N_TEST, rng)
        metadata = persistence_fn(path, data, scenario_id=scenario_id, role="test",
                                  rng_metadata=rng_metadata)
        if not metadata.get("file_sha256") or not isinstance(metadata.get("arrays"), dict):
            raise RuntimeError("test dataset persistence did not return file and array fingerprints")
        manifest["data_access_events"].append({"event": "test_data_generated_and_persisted",
            "scenario_id": scenario_id, "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "path": metadata.get("path", _relative(path)), "size_bytes": metadata.get("size_bytes", path.stat().st_size),
            "dataset_sha256": metadata["file_sha256"],
            "array_fingerprints": metadata["arrays"]})
        _atomic_json(manifest_path, manifest)
        return data, metadata
    except Exception as exc:
        _record_failure(manifest, manifest_path, exc, stage="test_data_generation")
        raise


def _verify_test_generation_prerequisites(manifest: dict, manifest_path: Path) -> None:
    attestations = manifest.get("data_use_attestations", {})
    required = (
        "calibration_used_only_for_calibration_and_delta_grid_construction_validation",
        "calibration_never_used_for_final_test_performance_metrics",
        "test_never_used_for_calibration_pricing_grid_selection_checkpoint_selection_or_training",
        "test_generated_only_after_provenance_and_calibration_records_persisted",
        "test_access_recorded_before_generation_starts",
    )
    if any(attestations.get(key) is not True for key in required):
        raise RuntimeError("data-use attestations are absent or false")
    scenario_rows = manifest.get("scenarios", [])
    if len(scenario_rows) != len(SCENARIOS) or any(not row.get("calibration_data") for row in scenario_rows):
        raise RuntimeError("all scenario calibration fingerprints must be persisted before test generation")
    if len(manifest.get("checkpoints", [])) != 35:
        raise RuntimeError("frozen checkpoint inventory must be persisted before test generation")
    persisted = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if persisted.get("status", {}).get("current") != "evaluation_in_progress":
        raise RuntimeError("evaluation provenance status is not persisted before test generation")
    if len(persisted.get("scenarios", [])) != len(SCENARIOS) or any(
            not row.get("calibration_data") for row in persisted.get("scenarios", [])):
        raise RuntimeError("calibration records are not durably persisted before test generation")
    if len(persisted.get("checkpoints", [])) != 35 or not persisted.get("code_revision") or not persisted.get("stage9d_freeze_manifest"):
        raise RuntimeError("required checkpoint/code/freeze provenance is not persisted before test generation")
    if any(persisted.get("data_use_attestations", {}).get(key) is not True for key in required):
        raise RuntimeError("data-use attestations are not durably persisted before test generation")
    for field in ("checkpoints", "scenarios", "code_revision", "stage9d_freeze_manifest", "data_use_attestations"):
        if canonical_sha256(persisted.get(field)) != canonical_sha256(manifest.get(field)):
            raise RuntimeError(f"persisted {field} differs from the current in-memory provenance record")


def _new_manifest(checkpoints: list[dict], freeze_path: Path, root: Path, out: Path,
                  preflight_plan: dict[str, Any]) -> dict:
    git = _git_revision(root)
    return {
        "schema_version": "deephedge.stage10.evaluation.v1",
        "experiment_id": "heston_stage10_market_parameter_robustness",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": git, "code_revision": _code_revision(root),
        "preflight_plan": preflight_plan,
        "reproducibility": {"reproducible_source_snapshot": bool(git["worktree_clean"]),
                            "dirty_worktree_diff_sha256": git["worktree_diff_sha256"]},
        "stage9d_freeze_manifest": {"path": _relative(freeze_path, root),
                                    "sha256": file_sha256(freeze_path)},
        "evaluation_cost_levels": list(EVALUATION_EPS),
        "cost_convention": "existing proportional transaction cost; charged once at t_k from zero initial holding; no maturity liquidation",
        "fixed_positions_across_evaluation_cost_levels": True,
        "common_test_paths_within_scenario": True,
        "independent_test_datasets_across_scenarios": True,
        "checkpoints": checkpoints, "scenarios": [], "results": [], "paired_comparisons": [],
        "checkpoint_load_verifications": [],
        "data_use_attestations": {
            "calibration_used_only_for_calibration_and_delta_grid_construction_validation": True,
            "calibration_never_used_for_final_test_performance_metrics": True,
            "test_never_used_for_calibration_pricing_grid_selection_checkpoint_selection_or_training": True,
            "test_generated_only_after_provenance_and_calibration_records_persisted": True,
            "test_access_recorded_before_generation_starts": True,
            "control_flow_basis": "calibration loop and all scenario records complete before evaluation phase; test helper verifies persisted records, marks access and atomically writes the start event before invoking simulation",
        },
        "outputs": [], "status": {"current": "planned", "test_data_accessed": False, "transitions": [
            {"state": "planned", "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "test_data_accessed": False}]}, "data_access_events": [],
        "runtime_environment": {"python": sys.version, "platform": platform.platform(),
                                "numpy": np.__version__, "torch": torch.__version__,
                                "device": "cpu"},
        "run_configuration": {"common_market": COMMON, "scenarios": list(SCENARIOS),
                              "n_calibration_paths": N_CALIBRATION, "n_test_paths": N_TEST,
                              "calibration_seed_root": CALIBRATION_SEED_ROOT,
                              "test_seed_root": TEST_SEED_ROOT, "grid": GRID},
    }


def _transition(manifest: dict, state: str, *, detail: str | None = None,
                test_data_accessed: bool | None = None) -> None:
    old = manifest["status"]["current"]
    if state not in _ALLOWED_TRANSITIONS.get(old, set()):
        raise ValueError(f"invalid Stage 10 status transition {old!r} -> {state!r}")
    entry = {"state": state, "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if detail is not None:
        entry["detail"] = detail
    if test_data_accessed is not None:
        entry["test_data_accessed"] = bool(test_data_accessed)
    manifest["status"]["current"] = state
    manifest["status"]["transitions"].append(entry)


def build_preflight(root: Path = ROOT) -> dict[str, Any]:
    """Validate artifacts and construct a no-simulation experiment plan."""
    root = Path(root)
    checkpoints = validate_checkpoint_inventory(root)
    freeze = root / "results/heston_stage9/phase_d_cost_aware_training/all_training_checkpoints_frozen.json"
    scenarios = [scenario_parameters(s) for s in SCENARIOS]
    git = _git_revision(root)
    code_revision = {"git_commit": git["commit"], "source_sha256": _code_revision(root)}
    code_revision["revision_id"] = _preflight_revision_id(code_revision)
    return {"schema_version": PREFLIGHT_SCHEMA_VERSION,
            "code_revision": code_revision,
            "checkpoint_count": len(checkpoints),
            "checkpoints": checkpoints, "stage9d_freeze_manifest": {
                "path": _relative(freeze, root), "sha256": file_sha256(freeze)},
            "scenarios": scenarios, "evaluation_cost_levels": list(EVALUATION_EPS),
            "n_calibration_paths": N_CALIBRATION, "n_test_paths": N_TEST,
            "simulation_started": False, "test_data_accessed": False}


def _preflight_revision_id(code_revision: dict[str, Any]) -> str:
    identity = {key: value for key, value in code_revision.items() if key != "revision_id"}
    return canonical_sha256(identity)[:12]


def _current_preflight_filename(plan: dict) -> str:
    code_revision = plan.get("code_revision")
    if not isinstance(code_revision, dict):
        raise ValueError("preflight plan lacks code revision metadata")
    revision_id = code_revision.get("revision_id")
    if not revision_id or revision_id != _preflight_revision_id(code_revision):
        raise ValueError("preflight plan revision id does not match its code revision")
    return f"{PREFLIGHT_FILENAME_PREFIX}{revision_id}.json"


def _plan_paths(out: Path, plan: dict) -> tuple[Path, Path, Path]:
    out = Path(out)
    filename = _current_preflight_filename(plan)
    return out / HISTORICAL_PREFLIGHT_FILENAME, out / filename, out / f"{filename}.sha256"


def _is_known_preflight_artifact(name: str) -> bool:
    if name in {HISTORICAL_PREFLIGHT_FILENAME, LEGACY_PREFLIGHT_FILENAME,
                LEGACY_PREFLIGHT_SHA_FILENAME}:
        return True
    return re.fullmatch(r"preflight_plan_[0-9a-f]{12}\.json(?:\.sha256)?", name) is not None


def _plan_json_bytes(plan: dict) -> bytes:
    return (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _validate_current_preflight(plan: dict, out: Path, root: Path = ROOT) -> dict[str, Any]:
    """Validate the revision-bound plan and return its exact file identity."""
    historical_path, current_path, digest_path = _plan_paths(out, plan)
    if not current_path.is_file():
        raise FileNotFoundError(
            f"current Stage 10 preflight plan is missing: {current_path}; "
            f"historical {historical_path.name} is not a substitute")
    if not digest_path.is_file():
        raise FileNotFoundError(f"current Stage 10 preflight digest is missing: {digest_path}")
    plan_bytes = current_path.read_bytes()
    plan_sha = hashlib.sha256(plan_bytes).hexdigest()
    expected_sha = digest_path.read_text(encoding="ascii").strip()
    if not expected_sha or plan_sha != expected_sha:
        raise ValueError(f"current Stage 10 preflight SHA-256 mismatch: {current_path}")
    try:
        saved_plan = json.loads(plan_bytes)
    except Exception as exc:
        raise ValueError(f"current Stage 10 preflight plan is not valid JSON: {current_path}") from exc
    if saved_plan != plan:
        raise ValueError("current Stage 10 preflight plan differs from the validated inventory")
    if saved_plan.get("schema_version") != PREFLIGHT_SCHEMA_VERSION:
        raise ValueError("current Stage 10 preflight plan schema/version mismatch")
    code_revision = saved_plan.get("code_revision")
    if (not isinstance(code_revision, dict) or not code_revision.get("git_commit")
            or not code_revision.get("source_sha256")
            or code_revision.get("revision_id") != _preflight_revision_id(code_revision)):
        raise ValueError("current Stage 10 preflight plan lacks code revision provenance")
    return {"path": _relative(current_path, root), "filename": current_path.name,
            "schema_version": saved_plan["schema_version"],
            "code_revision": code_revision, "sha256": plan_sha}


def _save_preflight(plan: dict, out: Path = OUT) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _, current_path, digest_path = _plan_paths(out, plan)
    unexpected = sorted(path.name for path in out.iterdir()
                        if not _is_known_preflight_artifact(path.name))
    if unexpected:
        raise FileExistsError(f"refusing to save a preflight plan into non-preflight Stage 10 output: {unexpected}")
    if current_path.exists() != digest_path.exists():
        raise FileExistsError(
            "current Stage 10 preflight plan and digest are incomplete; inspect them before retrying")
    if current_path.exists():
        return _validate_current_preflight(plan, out)

    # The old v1 plan is an immutable historical record. Do not parse, rewrite,
    # rename, or use it as a fallback for this revision-bound plan.
    plan_bytes = _plan_json_bytes(plan)
    _atomic_bytes(current_path, plan_bytes)
    _atomic_bytes(digest_path, (hashlib.sha256(plan_bytes).hexdigest() + "\n").encode("ascii"))
    return _validate_current_preflight(plan, out)


def _predict(model: DeepHedge, S: np.ndarray, V: np.ndarray, batch: int = 512) -> np.ndarray:
    features = make_features_heston(torch.as_tensor(S, dtype=torch.float32),
                                    torch.as_tensor(V, dtype=torch.float32),
                                    COMMON["s0"], COMMON["b"])
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(S), batch):
            chunks.append(model(features[start:start + batch]).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float64, copy=False)


def _distribution(values: np.ndarray) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)),
            "p50": float(np.quantile(values, .50)), "p95": float(np.quantile(values, .95)),
            "p99": float(np.quantile(values, .99)), "max": float(np.max(values))}


def _evaluate(S: np.ndarray, delta: np.ndarray, payoff: np.ndarray, premium: float,
              epsilon: float) -> tuple[dict, np.ndarray]:
    S = np.asarray(S, dtype=np.float64); delta = np.asarray(delta, dtype=np.float64)
    previous = np.concatenate((np.zeros_like(delta[:, :1]), delta[:, :-1]), axis=1)
    trade = delta - previous
    instrument_cost = epsilon * (S[:, :-1, :] * np.abs(trade)).sum(axis=1)
    result = terminal_pnl_breakdown(torch.as_tensor(S), torch.as_tensor(delta),
                                    torch.as_tensor(payoff, dtype=torch.float64), premium,
                                    epsilon, liquidate_at_T=False)
    pnl = result["pnl"].cpu().numpy()
    cost = result["costs"].cpu().numpy()
    if not np.allclose(instrument_cost.sum(axis=1), cost, rtol=1e-10, atol=1e-10):
        raise RuntimeError("instrument costs disagree with existing portfolio accounting")
    if np.any(cost < 0) or not np.allclose(pnl, -payoff + premium + result["gains"].cpu().numpy() - cost):
        raise RuntimeError("transaction-cost accounting invariant failed")
    turnover = np.abs(trade).sum(axis=1)
    if not np.allclose(turnover.sum(axis=1), result["turnover"].cpu().numpy(), rtol=1e-10, atol=1e-10):
        raise RuntimeError("instrument turnover disagrees with existing portfolio accounting")
    se = float(np.std(pnl, ddof=1) / np.sqrt(pnl.size))
    metrics = {
        "mean_pnl": float(np.mean(pnl)), "mean_pnl_se": se,
        "mean_pnl_ci95": [float(np.mean(pnl) - 1.96 * se), float(np.mean(pnl) + 1.96 * se)],
        "pnl_std": float(np.std(pnl, ddof=1)), "mse": float(np.mean(pnl ** 2)),
        "rmse": float(np.sqrt(np.mean(pnl ** 2))),
        "cvar95_loss": float(empirical_cvar(torch.as_tensor(-pnl), .95)),
        "cvar99_loss": float(empirical_cvar(torch.as_tensor(-pnl), .99)),
        "transaction_cost_total": _distribution(cost),
        "transaction_cost_stock": _distribution(instrument_cost[:, 0]),
        "transaction_cost_variance_swap": _distribution(instrument_cost[:, 1]),
        "turnover_total": _distribution(turnover.sum(axis=1)),
        "turnover_stock": _distribution(turnover[:, 0]),
        "turnover_variance_swap": _distribution(turnover[:, 1]),
        "stock_holding_abs": _distribution(np.abs(delta[:, :, 0]).reshape(-1)),
        "variance_swap_holding_abs": _distribution(np.abs(delta[:, :, 1]).reshape(-1)),
        "gross_pnl_mean": float(np.mean(pnl + cost)),
        "gross_pnl_std": float(np.std(pnl + cost, ddof=1)),
        "positions_reused_across_cost_levels": True,
        "liquidate_at_T": False,
    }
    return metrics, pnl


def _interpolation_validation(grid, params: dict, calibration: dict[str, np.ndarray],
                              scenario_index: int) -> dict[str, Any]:
    S, V = calibration["S"], calibration["V"]
    rng = np.random.default_rng(np.random.SeedSequence([CALIBRATION_SEED_ROOT, scenario_index, 991]))
    count = min(int(GRID["validation_states"]), S.shape[0] * COMMON["n_steps"])
    flat = rng.choice(S.shape[0] * COMMON["n_steps"], size=count, replace=False)
    path_idx, step_idx = flat // COMMON["n_steps"], flat % COMMON["n_steps"]
    tau = COMMON["T"] - step_idx * COMMON["T"] / COMMON["n_steps"]
    spot = S[path_idx, step_idx, 0]
    variance = V[path_idx, step_idx]
    estimate = grid.evaluate(tau, spot, variance, out_of_grid="raise")
    h = params["heston"]
    ds, dv = heston_greeks(tau, spot, variance, COMMON["K"], h["alpha"], h["b"], h["rho"], h["sigma"])
    denominator = -np.expm1(-h["alpha"] * tau) / h["alpha"]
    reference = np.column_stack((ds, dv / denominator))
    error = np.abs(estimate - reference)
    return {"sample_count": count, "selection": "deterministic sample from calibration paths only",
            "stock_delta_abs_error": _distribution(error[:, 0]),
            "variance_swap_delta_abs_error": _distribution(error[:, 1]),
            "stock_delta_max_relative_error_ref_abs_gt_1e-6": float(np.max(
                error[np.abs(reference[:, 0]) > 1e-6, 0] / np.abs(reference[np.abs(reference[:, 0]) > 1e-6, 0])))
                if np.any(np.abs(reference[:, 0]) > 1e-6) else None,
            "variance_swap_delta_max_relative_error_ref_abs_gt_1e-6": float(np.max(
                error[np.abs(reference[:, 1]) > 1e-6, 1] / np.abs(reference[np.abs(reference[:, 1]) > 1e-6, 1])))
                if np.any(np.abs(reference[:, 1]) > 1e-6) else None,
            "out_of_grid_count": int(grid.last_out_of_grid_count)}


def _calibration_grid(params: dict, calibration: dict[str, np.ndarray], out: Path) -> tuple[Any, dict]:
    S, V = calibration["S"], calibration["V"]
    x = np.log(S[:, :, 0] / COMMON["K"])
    bounds = {"x_min": float(x.min()), "x_max": float(x.max()),
              "variance_min": 0.0, "variance_max": float(V.max())}
    grid = build_grid(params, COMMON["n_steps"], x_range=(bounds["x_min"], bounds["x_max"]),
                      v_range=(0.0, bounds["variance_max"]), n_x=GRID["n_x"], n_v=GRID["n_v"],
                      cache_dir=out / "grid_cache", spacing=GRID["spacing"],
                      transforms=tuple(GRID["transforms"]), method=GRID["method"])
    grid_identity = {"params": params, "bounds": bounds, "n_x": GRID["n_x"], "n_v": GRID["n_v"],
                     "spacing": GRID["spacing"], "transforms": GRID["transforms"],
                     "method": GRID["method"], "out_of_grid_policy": GRID["out_of_grid"]}
    pad = .05 * (bounds["x_max"] - bounds["x_min"])
    cache_identity = {
        "h": {k: float(params["heston"][k]) for k in ("alpha", "b", "rho", "sigma")},
        "T": float(params["T"]), "n_steps": int(COMMON["n_steps"]),
        "strikes": (float(COMMON["K"]),), "payoff": "call",
        "train_x": [bounds["x_min"] - pad, bounds["x_max"] + pad],
        "train_vmax": bounds["variance_max"] * 1.25,
        "n_x": GRID["n_x"], "n_v": GRID["n_v"],
        "spacing": GRID["spacing"], "method": GRID["method"],
    }
    grid_identity["cache_identity_sha256"] = hashlib.sha256(
        json.dumps(cache_identity, sort_keys=True).encode()).hexdigest()
    grid_identity["cache_key"] = grid_identity["cache_identity_sha256"][:20]
    if grid.params != {k: float(params["heston"][k]) for k in ("alpha", "b", "rho", "sigma")}:
        raise RuntimeError("Heston delta grid parameters do not match current market scenario")
    return grid, grid_identity


def _save_plot(metrics: list[dict], out: Path) -> None:
    labels = [f"{row['scenario_id']}\n{row['strategy_id']}\nε={row['evaluation_cost_eps']:g}"
              for row in metrics]
    means = [row["metrics"]["mse"] for row in metrics]
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.plot(np.arange(len(means)), means, ".", alpha=.65)
    ax.set_ylabel("Test terminal P&L MSE")
    ax.set_xlabel("Scenario / strategy / evaluation cost row")
    ax.set_title("Stage 10 out-of-sample net hedging error")
    ax.grid(True, alpha=.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _aggregate_checkpoint_seeds(rows: list[dict]) -> list[dict[str, Any]]:
    """Summarize across model seeds separately from each row's path-level SE."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if row["seed"] is None:
            continue
        key = (row["scenario_id"], row["strategy_id"], row["training_cost_eps"],
               row["evaluation_cost_eps"])
        groups.setdefault(key, []).append(row)
    metric_names = ("mean_pnl", "pnl_std", "mse", "rmse", "cvar95_loss", "cvar99_loss",
                    "transaction_cost_total", "turnover_stock", "turnover_variance_swap")
    output = []
    for key, group in sorted(groups.items()):
        if len(group) != len(SEEDS) or {int(r["seed"]) for r in group} != set(SEEDS):
            raise RuntimeError(f"seed aggregate is incomplete: {key}")
        row = {"scenario_id": key[0], "strategy_id": key[1],
               "training_cost_eps": key[2], "evaluation_cost_eps": key[3],
               "seed_count": len(group), "seed_values": sorted(int(r["seed"]) for r in group),
               "aggregation_unit": "trained-checkpoint seed; excludes path-level sampling uncertainty"}
        for name in metric_names:
            values = np.array([r["metrics"][name] if not isinstance(r["metrics"][name], dict)
                               else r["metrics"][name]["mean"] for r in group], dtype=float)
            row[name] = {"mean_across_seeds": float(values.mean()),
                         "sd_across_seeds_ddof1": float(values.std(ddof=1))}
        output.append(row)
    return output


def _write_report(manifest: dict, out: Path) -> None:
    rows = manifest["results"]
    lines = ["# Stage 10: Heston Market Parameter Robustness", "",
             "Evaluation only: existing frozen models, no retraining. Each scenario has independent calibration and test paths; strategies share test paths within a scenario. Model positions are generated once and reused across the three evaluation cost levels.", "",
             f"Paths per scenario: {N_CALIBRATION:,} calibration and {N_TEST:,} test. Evaluation epsilons: {', '.join(map(str, EVALUATION_EPS))}.", "",
             "Monte Carlo standard errors and intervals are path-level. Differences across the five trained model seeds are summarized separately; five seeds do not support strong significance claims.", "",
             "| Scenario | Strategy | Seed | Training ε | Evaluation ε | Mean P&L | SE | 95% CI | Std P&L | MSE | CVaR95 loss | CVaR99 loss | Mean cost | Stock turnover | Swap turnover | OOG states |",
             "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        m = row["metrics"]
        ci = m["mean_pnl_ci95"]
        lines.append(f"| {row['scenario_id']} | {row['strategy_id']} | {row.get('seed', '')} | {row.get('training_cost_eps', '')} | {row['evaluation_cost_eps']:g} | {m['mean_pnl']:.6g} | {m['mean_pnl_se']:.4g} | [{ci[0]:.6g}, {ci[1]:.6g}] | {m['pnl_std']:.6g} | {m['mse']:.6g} | {m['cvar95_loss']:.6g} | {m['cvar99_loss']:.6g} | {m['transaction_cost_total']['mean']:.6g} | {m['turnover_stock']['mean']:.6g} | {m['turnover_variance_swap']['mean']:.6g} | {row.get('out_of_grid_count', 0)} |")
    lines += ["", "## Across-checkpoint-seed summaries", "",
              "Mean and sample standard deviation are computed across the five independently trained checkpoint seeds. These are separate from the per-row path-level Monte Carlo standard errors above.", "",
              "| Scenario | Strategy | Train ε | Eval ε | Mean of seed MSEs | SD of seed MSEs | Mean of seed CVaR95 | SD of seed CVaR95 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for agg in manifest.get("seed_aggregates", []):
        lines.append(f"| {agg['scenario_id']} | {agg['strategy_id']} | {agg['training_cost_eps']:g} | {agg['evaluation_cost_eps']:g} | {agg['mse']['mean_across_seeds']:.6g} | {agg['mse']['sd_across_seeds_ddof1']:.6g} | {agg['cvar95_loss']['mean_across_seeds']:.6g} | {agg['cvar95_loss']['sd_across_seeds_ddof1']:.6g} |")
    lines += ["", "## Interpretation limits", "",
              "The policies are evaluated without retraining or normalization changes. Scenario results measure distribution shift for these fixed policies and do not estimate the best achievable cost-aware hedge in each changed market. Test payoffs are compared with scenario-specific exact premiums; their sample mean is only a Monte Carlo diagnostic. No statistical-significance claim is made from the five checkpoint seeds.", ""]
    _atomic_bytes(out / "report.md", "\n".join(lines).encode("utf-8"))


def _record_output(manifest: dict, path: Path, root: Path) -> dict:
    return {"path": _relative(path, root), "size_bytes": path.stat().st_size,
            "sha256": file_sha256(path)}


def _output_inventory(out: Path, root: Path) -> list[dict[str, Any]]:
    return [_record_output({}, path, root) for path in sorted(Path(out).rglob("*"))
            if path.is_file() and path.name != "experiment_manifest.json"]


def _verify_output_inventory(out: Path, root: Path, inventory: list[dict[str, Any]]) -> None:
    expected = {row["path"]: row for row in inventory}
    actual_paths = {path for path in Path(out).rglob("*")
                    if path.is_file() and path.name != "experiment_manifest.json"}
    if {_relative(p, root) for p in actual_paths} != set(expected):
        raise RuntimeError("Stage 10 output inventory does not cover the files on disk")
    for path in actual_paths:
        row = expected[_relative(path, root)]
        if path.stat().st_size != row["size_bytes"] or file_sha256(path) != row["sha256"]:
            raise RuntimeError(f"Stage 10 output hash verification failed: {path}")


def _failure_artifact_inventory(out: Path, root: Path) -> list[dict[str, Any]]:
    """Best-effort inventory that preserves unreadable and partial files explicitly."""
    out, root = Path(out), Path(root)
    if not out.exists():
        return []
    persisted_datasets: dict[str, str] = {}
    registered_outputs: dict[str, str | None] = {}
    manifest_path = out / "experiment_manifest.json"
    if manifest_path.is_file():
        try:
            prior = json.loads(manifest_path.read_text(encoding="utf-8"))
            for output in prior.get("outputs", []):
                if output.get("path"):
                    registered_outputs[output["path"]] = output.get("sha256")
            for scenario in prior.get("scenarios", []):
                for field in ("calibration_data", "test_data"):
                    dataset = scenario.get(field)
                    if dataset and dataset.get("path"):
                        persisted_datasets[dataset["path"]] = dataset.get("file_sha256")
            for event in prior.get("data_access_events", []):
                if event.get("event") == "test_data_generated_and_persisted":
                    if event.get("path"):
                        persisted_datasets[event["path"]] = event.get("dataset_sha256")
        except Exception:
            pass
    inventory = []
    try:
        paths = sorted(out.rglob("*"))
    except Exception as exc:
        return [{"path": _relative(out, root), "size_bytes": None, "sha256": None,
                 "status": "artifact_inventory_traversal_failed",
                 "error": f"{type(exc).__name__}: {exc}"}]

    def absolute_key(value: str) -> str:
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = root / candidate
        return os.path.normcase(str(candidate.resolve()))

    registered_by_abs = {absolute_key(name): digest for name, digest in registered_outputs.items()}
    datasets_by_abs = {absolute_key(name): digest for name, digest in persisted_datasets.items()}
    for path in paths:
        if not path.is_file():
            continue
        row = {"path": _relative(path, root), "size_bytes": None, "sha256": None,
               "status": "present_unverified"}
        try:
            row["size_bytes"] = path.stat().st_size
            row["sha256"] = file_sha256(path)
            if path.name == "experiment_manifest.json":
                row["status"] = "manifest_pre_failure_snapshot_hash"
            elif path.name.endswith(".tmp") or ".tmp" in path.name:
                row["status"] = "incomplete_temporary_artifact"
            elif absolute_key(str(path)) in datasets_by_abs:
                expected_hash = datasets_by_abs[absolute_key(str(path))]
                row["status"] = ("verified_dataset_archive" if expected_hash == row["sha256"]
                                 else "dataset_archive_hash_mismatch")
            elif absolute_key(str(path)) in registered_by_abs:
                expected_hash = registered_by_abs[absolute_key(str(path))]
                row["status"] = ("previously_registered_output" if expected_hash == row["sha256"]
                                 else "registered_output_hash_mismatch")
            elif path.suffix == ".npz":
                row["status"] = "incomplete_or_unregistered_archive"
            elif path.name != "experiment_manifest.json":
                row["status"] = "unregistered_or_incomplete_output"
            else:
                row["status"] = "readable_hash_recorded_completion_unverified"
        except Exception as exc:
            row["status"] = "unreadable_or_incomplete"
            row["error"] = f"{type(exc).__name__}: {exc}"
        inventory.append(row)
    return inventory


def _record_failure(manifest: dict, manifest_path: Path, exc: Exception, *, stage: str,
                    root: Path = ROOT) -> None:
    """Fail closed and durably record the error plus all discoverable artifacts."""
    prior_state = manifest["status"]["current"]
    if prior_state != "failed":
        _transition(manifest, "failed", detail=f"{type(exc).__name__}: {exc}",
                    test_data_accessed=manifest["status"].get("test_data_accessed", False))
    artifacts = _failure_artifact_inventory(Path(manifest_path).parent, root)
    manifest["failure"] = {
        "stage": stage or prior_state, "exception_type": type(exc).__name__, "message": str(exc),
        "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "artifact_inventory": artifacts,
        "recovery_policy": "fail closed: do not resume or overwrite; inspect/archive this failed run and start a fresh run directory",
    }
    _atomic_json(manifest_path, manifest)


def _run_experiment(root: Path = ROOT, out: Path = OUT) -> None:
    root, out = Path(root), Path(out)
    if out.exists() and any(out.iterdir()):
        unexpected = [path for path in out.iterdir() if not _is_known_preflight_artifact(path.name)]
        if unexpected:
            status_path = out / "experiment_manifest.json"
            state = None
            if status_path.is_file():
                try:
                    state = json.loads(status_path.read_text(encoding="utf-8")).get("status", {}).get("current")
                except Exception:
                    state = "unreadable_manifest"
            raise FileExistsError(
                f"refusing automatic resume/overwrite of existing Stage 10 output {out} "
                f"(state={state!r}); inspect/archive it before starting a fresh run")
    plan = build_preflight(root)
    preflight_identity = _validate_current_preflight(plan, out, root)
    checkpoints = plan["checkpoints"]
    freeze_path = root / plan["stage9d_freeze_manifest"]["path"]
    manifest = _new_manifest(checkpoints, freeze_path, root, out, preflight_identity)
    out.mkdir(parents=True, exist_ok=True)
    _atomic_json(out / "experiment_manifest.json", manifest)
    try:
        _transition(manifest, "calibration_in_progress", detail="Generating independent scenario calibration data")
        _atomic_json(out / "experiment_manifest.json", manifest)
        calibration_paths = {}
        for i, scenario in enumerate(SCENARIOS):
            params = scenario_parameters(scenario)
            rng, rng_meta = _scenario_rng(CALIBRATION_SEED_ROOT, i, "calibration")
            data = _simulate_dataset(params, N_CALIBRATION, rng)
            path = out / "data" / scenario["scenario_id"] / "calibration.npz"
            data_meta = _save_dataset(path, data, scenario_id=scenario["scenario_id"],
                                      role="calibration", rng_metadata=rng_meta)
            calibration_paths[scenario["scenario_id"]] = path
            grid, grid_meta = _calibration_grid(params, data, out)
            interp_meta = _interpolation_validation(grid, params, data, i)
            premium = heston_call_price(COMMON["s0"], COMMON["K"], COMMON["T"], COMMON["v0"],
                                        params["heston"]["alpha"], COMMON["b"],
                                        params["heston"]["rho"], params["heston"]["sigma"])
            manifest["scenarios"].append({**params, "premium": premium,
                "premium_method": "heston_call_price; little-trap Fourier price",
                "variance_swap": {"running_integral": "left endpoint, accumulated on simulator fine grid",
                                  "remaining_integral_parameters": {"alpha": params["heston"]["alpha"], "b": COMMON["b"]},
                                  "delta_conversion_denominator": "(1-exp(-alpha*tau))/alpha using scenario alpha"},
                "grid": grid_meta, "greek_interpolation_validation": interp_meta,
                "calibration_data": data_meta,
                "test_data": None, "out_of_grid_counts": {"calibration_validation": interp_meta["out_of_grid_count"]}})
            # Keep peak memory to one scenario's calibration pool.
            del data, grid
        _transition(manifest, "calibration_completed", detail="All scenario grids and calibration-only Greek validations complete")
        _atomic_json(out / "experiment_manifest.json", manifest)
        _transition(manifest, "evaluation_in_progress", detail="Generating independent test datasets and evaluating frozen policies",
                    test_data_accessed=False)
        _atomic_json(out / "experiment_manifest.json", manifest)
        all_rows = []
        paired_rows = []
        pnl_archive = {}
        cp_by_seed = {}
        for record in checkpoints:
            cp_by_seed.setdefault(int(record["seed"]), []).append(record)
        for i, scenario in enumerate(SCENARIOS):
            sid = scenario["scenario_id"]
            params = scenario_parameters(scenario)
            with np.load(calibration_paths[sid], allow_pickle=False) as archive:
                cal = {"S": archive["S"].copy(), "V": archive["V"].copy()}
            rng, rng_meta = _scenario_rng(TEST_SEED_ROOT, i, "test")
            test_path = out / "data" / sid / "test.npz"
            test, test_meta = _generate_and_persist_test_dataset(
                manifest, scenario_id=sid, params=params, rng=rng, rng_metadata=rng_meta,
                path=test_path, manifest_path=out / "experiment_manifest.json")
            S, V = test["S"], test["V"]
            payoff = european_call(S[:, -1, 0], COMMON["K"])
            h = params["heston"]
            premium = heston_call_price(COMMON["s0"], COMMON["K"], COMMON["T"], COMMON["v0"],
                                        h["alpha"], COMMON["b"], h["rho"], h["sigma"])
            payoff_se = float(np.std(payoff, ddof=1) / np.sqrt(len(payoff)))
            scen_record = next(row for row in manifest["scenarios"] if row["scenario_id"] == sid)
            scen_record["test_data"] = test_meta
            scen_record["premium_payoff_diagnostic"] = {"exact_premium": premium,
                "monte_carlo_payoff_mean": float(payoff.mean()), "payoff_mean_se": payoff_se,
                "difference_mean_minus_premium": float(payoff.mean() - premium)}
            grid, _ = _calibration_grid(params, cal, out)
            d_delta = model_delta_heston(S, V, params, grid=grid, out_of_grid="direct")
            oob_delta = int(grid.last_out_of_grid_count)
            del cal
            strategy_positions: list[tuple[dict, np.ndarray, int]] = [
                ({"strategy_id": "no_hedge", "seed": None, "checkpoint_sha256": None,
                  "configuration_sha256": None, "training_cost_eps": None},
                 np.zeros((N_TEST, COMMON["n_steps"], 2), dtype=np.float64), 0),
                ({"strategy_id": "heston_delta", "seed": None, "checkpoint_sha256": None,
                  "configuration_sha256": None, "training_cost_eps": None}, d_delta, oob_delta),
            ]
            for rec in cp_by_seed.values():
                for checkpoint in rec:
                    cfg = checkpoint["configuration"]
                    model, _ = _load_policy_model(
                        checkpoint, root=root, manifest=manifest,
                        manifest_path=out / "experiment_manifest.json", scenario_id=sid)
                    delta = _predict(model, S, V)
                    strategy_positions.append(({
                        "strategy_id": (checkpoint["policy_id"] if checkpoint["policy_id"] == "frictionless_baseline"
                                         else f"{checkpoint['policy_id']}_train_eps_{checkpoint['training_cost_eps']:.4f}".replace(".", "p")),
                        "policy_family": checkpoint["policy_id"], "seed": checkpoint["seed"],
                        "checkpoint_sha256": checkpoint["checkpoint_sha256"],
                        "configuration_sha256": checkpoint["configuration_sha256"],
                        "training_cost_eps": checkpoint["training_cost_eps"],
                        "turnover_reg": checkpoint["turnover_reg"],
                        "selected_iteration": checkpoint["selected_iteration"]}, delta, 0))
            pnl_by_strategy_cost = {}
            for identity, delta, oob_count in strategy_positions:
                for eps in EVALUATION_EPS:
                    metrics, pnl = _evaluate(S, delta, payoff, premium, eps)
                    row = {"scenario_id": sid, "scenario_parameters_sha256": canonical_sha256(params),
                           "strategy_id": identity["strategy_id"], "seed": identity["seed"],
                           "training_cost_eps": identity["training_cost_eps"],
                           "turnover_reg": identity.get("turnover_reg"),
                           "selected_iteration": identity.get("selected_iteration"),
                           "checkpoint_sha256": identity["checkpoint_sha256"],
                           "configuration_sha256": identity["configuration_sha256"],
                           "calibration_array_fingerprints": scen_record["calibration_data"]["arrays"],
                           "test_array_fingerprints": test_meta["arrays"],
                           "evaluation_cost_eps": eps,
                           "out_of_grid_count": oob_count if identity["strategy_id"] == "heston_delta" else 0,
                           "metrics": metrics}
                    all_rows.append(row)
                    pnl_by_strategy_cost[(identity["strategy_id"], identity["seed"], eps)] = pnl
                    pnl_archive[f"{sid}__{identity['strategy_id']}__seed_{identity['seed']}__eps_{eps:g}"] = pnl
            # Paired comparisons share the scenario's exact pathwise payoff and market paths.
            references = [("no_hedge", None), ("heston_delta", None)]
            for row in [r for r in all_rows if r["scenario_id"] == sid]:
                if row["strategy_id"] in {x[0] for x in references}:
                    continue
                eps = row["evaluation_cost_eps"]
                candidate = pnl_by_strategy_cost[(row["strategy_id"], row["seed"], eps)]
                for ref_name, ref_seed in references:
                    reference = pnl_by_strategy_cost[(ref_name, ref_seed, eps)]
                    def paired_stat(values):
                        mean = float(np.mean(values)); se = float(np.std(values, ddof=1) / np.sqrt(values.size))
                        return {"mean": mean, "path_level_se": se,
                                "ci95": [mean - 1.96 * se, mean + 1.96 * se]}
                    paired_rows.append({"scenario_id": sid, "strategy_id": row["strategy_id"],
                        "policy_family": row.get("policy_family"),
                        "seed": row["seed"], "evaluation_cost_eps": eps, "reference_strategy": ref_name,
                        "paired_comparison_group_id": f"{sid}:{row['seed']}:{eps:g}",
                        "net_pnl_difference_candidate_minus_reference": paired_stat(candidate - reference),
                        "mse_difference_candidate_minus_reference": paired_stat(candidate ** 2 - reference ** 2)})
        expected_rows = len(SCENARIOS) * (2 + 35) * len(EVALUATION_EPS)
        if len(all_rows) != expected_rows:
            raise RuntimeError(f"incomplete result matrix: expected {expected_rows}, got {len(all_rows)}")
        _atomic_json(out / "metrics.json", {"results": all_rows, "paired_comparisons": paired_rows})
        manifest["seed_aggregates"] = _aggregate_checkpoint_seeds(all_rows)
        _atomic_json(out / "seed_aggregates.json", manifest["seed_aggregates"])
        _atomic_json(out / "scenario_summary.json", {"scenarios": manifest["scenarios"]})
        np.savez_compressed(out / "pathwise_pnl.npz", **pnl_archive)
        _save_plot(all_rows, out / "pnl_mse_overview.png")
        manifest["results"] = all_rows
        manifest["paired_comparisons"] = paired_rows
        manifest["outputs"] = _output_inventory(out, root)
        _verify_output_inventory(out, root, manifest["outputs"])
        _transition(manifest, "evaluation_completed", detail=f"Verified {expected_rows} rows and evaluation-output hashes",
                    test_data_accessed=True)
        _atomic_json(out / "experiment_manifest.json", manifest)
        _transition(manifest, "reporting_in_progress")
        _atomic_json(out / "experiment_manifest.json", manifest)
        _write_report(manifest | {"results": all_rows}, out)
        manifest["outputs"] = _output_inventory(out, root)
        _verify_output_inventory(out, root, manifest["outputs"])
        _transition(manifest, "reporting_completed", detail=f"Verified {expected_rows} strategy/scenario/cost rows",
                    test_data_accessed=True)
        # Manifest is atomically finalized last; it inventories all other outputs.
        _atomic_json(out / "experiment_manifest.json", manifest)
    except Exception as exc:
        if manifest["status"]["current"] != "failed":
            _record_failure(manifest, out / "experiment_manifest.json", exc,
                            stage=manifest["status"]["current"], root=root)
        raise


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preflight", action="store_true", help="verify checkpoints and write a plan; no paths are generated")
    action.add_argument("--run", action="store_true", help="generate calibration/test paths and run the evaluation")
    parser.add_argument("--output-dir", type=Path, default=OUT,
                        help="Stage 10 output directory; use a new path to preserve a failed run")
    args = parser.parse_args(argv)
    if args.preflight:
        plan = build_preflight()
        _save_preflight(plan, args.output_dir)
        print(f"Preflight passed for {len(plan['checkpoints'])} checkpoints and {len(plan['scenarios'])} scenarios; no simulation performed.")
    else:
        _run_experiment(out=args.output_dir)
        print(f"Stage 10 evaluation complete: {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
