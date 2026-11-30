"""Small, synthetic validation tests for the Stage 10 evaluation runner."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_heston_stage10_robustness.py"
SPEC = importlib.util.spec_from_file_location("run_heston_stage10_robustness", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"cannot import Stage 10 runner: {SCRIPT}")
stage10 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage10)


def _config(seed=314159, eps=0.0, turnover=0.0):
    baseline = eps == 0.0
    run_name = (f"seed_{seed}_A_baseline" if baseline else
                stage10._stage9d_run_name(seed, eps,
                    "unregularized" if turnover == 0 else "turnover_001"))
    return {"run_name": run_name, "seed": seed, "n_steps": 30,
            "n_substeps": 16, "integral_rule": "left", "payoff": "call", "T": 30 / 365,
            "normalization": "layernorm", "output_scale": [1.0, 25.0],
            "recurrent_scale": [1.0, 25.0], "risk": "mse", "cost_eps": eps,
            "position_reg": 0.0, "turnover_reg": turnover, "s0": 100.0,
            "strike": 100.0, "heston": {"alpha": 1.0, "b": 0.04,
                "rho": -0.7, "sigma": 2.0, "v0": 0.04}}


def _write_checkpoint(tmp_path, cfg):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    checkpoint_path = tmp_path / "best.pt"
    model = stage10._model_from_config(cfg)
    torch.save({"config": cfg, "iteration": 10,
                "model_state_dict": model.state_dict()}, checkpoint_path)
    return checkpoint_path, config_path


def test_stage10_scenario_matrix_and_rng_streams_are_exact_and_distinct():
    assert len(stage10.SCENARIOS) == 7
    assert [(x["rho"], x["sigma"], x["alpha"]) for x in stage10.SCENARIOS] == [
        (-.70, 2., 1.), (-.85, 2., 1.), (-.55, 2., 1.),
        (-.70, 1.5, 1.), (-.70, 2.5, 1.), (-.70, 2., .5), (-.70, 2., 2.)]
    assert stage10.N_CALIBRATION == 20_000 and stage10.N_TEST == 10_000
    assert stage10.EVALUATION_EPS == (.0005, .001, .0025)
    cal_rng, cal_meta = stage10._scenario_rng(stage10.CALIBRATION_SEED_ROOT, 0, "calibration")
    test_rng, test_meta = stage10._scenario_rng(stage10.TEST_SEED_ROOT, 0, "test")
    other_rng, other_meta = stage10._scenario_rng(stage10.TEST_SEED_ROOT, 1, "test")
    assert len({cal_rng.integers(0, 2**32), test_rng.integers(0, 2**32),
                other_rng.integers(0, 2**32)}) == 3
    assert cal_meta["role"] == "calibration" and test_meta["role"] == "test"
    assert test_meta["scenario_index"] != other_meta["scenario_index"]


def test_stage10_checkpoint_verification_checks_hash_config_seed_and_architecture(tmp_path):
    cfg = _config()
    checkpoint, config = _write_checkpoint(tmp_path, cfg)
    record = stage10.verify_checkpoint(checkpoint, config, seed=314159,
        target_eps=0.0, turnover_reg=0.0, baseline=True, selected_iteration=10)
    assert record["strict_state_load_verified"]
    assert record["checkpoint_sha256"] == stage10.file_sha256(checkpoint)
    assert record["configuration_sha256"] == stage10.file_sha256(config)

    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        stage10.verify_checkpoint(checkpoint, config, seed=314159,
            target_eps=0.0, turnover_reg=0.0, baseline=True, selected_iteration=10,
            expected_checkpoint_hash="0" * 64)
    with pytest.raises(ValueError, match="seed mismatch"):
        stage10.verify_checkpoint(checkpoint, config, seed=271828,
            target_eps=0.0, turnover_reg=0.0, baseline=True, selected_iteration=10)


def test_stage10_transaction_costs_are_charged_once_and_positions_are_fixed():
    S = np.array([[[100., 10.], [101., 11.], [103., 12.]],
                  [[100., 10.], [99., 11.], [98., 13.]]])
    delta = np.array([[[1., 2.], [2., 1.]], [[0., 1.], [1., 3.]]])
    payoff = np.array([2., 1.])
    no_cost, pnl0 = stage10._evaluate(S, delta, payoff, 1.5, 0.0)
    with_cost, pnl1 = stage10._evaluate(S, delta, payoff, 1.5, .01)
    expected = .01 * (S[:, :-1, :] * np.abs(
        delta - np.concatenate((np.zeros_like(delta[:, :1]), delta[:, :-1]), axis=1))).sum(axis=(1, 2))
    assert no_cost["transaction_cost_total"]["mean"] == pytest.approx(0.)
    assert np.allclose(pnl0 - pnl1, expected)
    assert with_cost["positions_reused_across_cost_levels"]
    assert with_cost["liquidate_at_T"] is False
    assert with_cost["transaction_cost_stock"]["mean"] + with_cost["transaction_cost_variance_swap"]["mean"] == pytest.approx(with_cost["transaction_cost_total"]["mean"])


def _evaluation_manifest():
    manifest = {"status": {"current": "planned", "test_data_accessed": False,
                           "transitions": [{"state": "planned"}]}, "data_access_events": []}
    stage10._transition(manifest, "calibration_in_progress", test_data_accessed=False)
    stage10._transition(manifest, "calibration_completed", test_data_accessed=False)
    stage10._transition(manifest, "evaluation_in_progress", test_data_accessed=False)
    return manifest


def test_stage10_test_access_events_and_fingerprints_use_runner_helper(tmp_path):
    manifest = _evaluation_manifest()
    manifest_path = tmp_path / "manifest.json"
    stage10._atomic_json(manifest_path, manifest)
    arrays = {"S": np.zeros((2, 2, 2), dtype=np.float64),
              "V": np.ones((2, 2), dtype=np.float64)}
    observed = {}

    def mock_simulation(params, n_paths, rng):
        observed["manifest_at_generation"] = json.loads(manifest_path.read_text())
        assert observed["manifest_at_generation"]["status"]["test_data_accessed"] is True
        assert observed["manifest_at_generation"]["data_access_events"][-1]["event"] == "test_data_generation_started"
        return arrays

    def mock_persistence(path, data, *, scenario_id, role, rng_metadata):
        path.write_bytes(b"synthetic persisted test dataset")
        return {"file_sha256": "a" * 64,
                "arrays": {name: stage10.array_fingerprint(value) for name, value in data.items()},
                "path": str(path), "role": role, "scenario_id": scenario_id}

    returned, metadata = stage10._generate_and_persist_test_dataset(
        manifest, scenario_id="baseline", params={}, rng=np.random.default_rng(1),
        rng_metadata={"role": "test", "scenario_index": 0}, path=tmp_path / "test.npz",
        manifest_path=manifest_path, simulation_fn=mock_simulation,
        persistence_fn=mock_persistence)
    saved = json.loads(manifest_path.read_text())
    assert returned is arrays and metadata["file_sha256"] == "a" * 64
    assert saved["status"]["test_data_accessed"] is True
    assert [event["event"] for event in saved["data_access_events"]] == [
        "test_data_generation_started", "test_data_generated_and_persisted"]
    persisted = saved["data_access_events"][-1]
    assert persisted["dataset_sha256"] == "a" * 64
    assert persisted["array_fingerprints"]["S"] == stage10.array_fingerprint(arrays["S"])
    assert persisted["array_fingerprints"]["V"] == stage10.array_fingerprint(arrays["V"])


def test_stage10_failed_test_generation_marks_access_and_failure(tmp_path):
    manifest = _evaluation_manifest()
    manifest_path = tmp_path / "manifest.json"
    stage10._atomic_json(manifest_path, manifest)
    persisted = {"called": False}

    def mock_simulation(params, n_paths, rng):
        saved = json.loads(manifest_path.read_text())
        assert saved["status"]["test_data_accessed"] is True
        assert saved["data_access_events"][-1]["event"] == "test_data_generation_started"
        raise RuntimeError("synthetic test path generation failure")

    def mock_persistence(*args, **kwargs):
        persisted["called"] = True
        raise AssertionError("persistence must not run after generation failure")

    with pytest.raises(RuntimeError, match="synthetic test path generation failure"):
        stage10._generate_and_persist_test_dataset(
            manifest, scenario_id="baseline", params={}, rng=np.random.default_rng(2),
            rng_metadata={"role": "test", "scenario_index": 0}, path=tmp_path / "test.npz",
            manifest_path=manifest_path, simulation_fn=mock_simulation,
            persistence_fn=mock_persistence)
    failed = json.loads(manifest_path.read_text())
    assert failed["status"]["current"] == "failed"
    assert failed["status"]["test_data_accessed"] is True
    assert [event["event"] for event in failed["data_access_events"]] == ["test_data_generation_started"]
    assert not persisted["called"]
    with pytest.raises(ValueError, match="invalid Stage 10 status transition"):
        stage10._transition(manifest, "reporting_completed")


def test_stage10_array_fingerprint_binds_shape_dtype_and_bytes():
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    same_bytes = stage10.array_fingerprint(x.copy())
    changed_shape = stage10.array_fingerprint(x.reshape(2, 6))
    changed_dtype = stage10.array_fingerprint(x.astype(np.float64))
    assert same_bytes == stage10.array_fingerprint(x)
    assert changed_shape["shape"] != same_bytes["shape"]
    assert changed_dtype["dtype"] != same_bytes["dtype"]
    assert len(same_bytes["sha256"]) == 64


def test_stage10_seed_aggregate_is_separate_from_path_level_uncertainty():
    rows = []
    for seed in stage10.SEEDS:
        rows.append({"scenario_id": "baseline", "strategy_id": "cost_unregularized_eps_0p0005",
            "seed": seed, "training_cost_eps": .0005, "evaluation_cost_eps": .001,
            "metrics": {"mean_pnl": float(seed % 7), "pnl_std": 2., "mse": 4., "rmse": 2.,
                "cvar95_loss": 3., "cvar99_loss": 5.,
                "transaction_cost_total": {"mean": .1},
                "turnover_stock": {"mean": 1.}, "turnover_variance_swap": {"mean": 2.}}})
    aggregate = stage10._aggregate_checkpoint_seeds(rows)
    assert len(aggregate) == 1
    assert aggregate[0]["seed_count"] == 5
    assert aggregate[0]["aggregation_unit"].startswith("trained-checkpoint seed")
    assert "mean_across_seeds" in aggregate[0]["mse"]
    assert "path_level_se" not in aggregate[0]["mse"]
