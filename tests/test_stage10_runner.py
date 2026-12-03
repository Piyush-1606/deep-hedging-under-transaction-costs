"""Small, synthetic validation tests for the Stage 10 evaluation runner."""
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from types import SimpleNamespace

from deephedge.benchmarks import heston_delta_grid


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


def test_stage10_scenarios_use_grid_supported_call_payoff_name():
    assert {stage10.scenario_parameters(scenario)["payoff"]
            for scenario in stage10.SCENARIOS} == {"call"}


def test_stage10_calibration_grid_passes_call_identifier_to_builder(tmp_path, monkeypatch):
    scenario_params = stage10.scenario_parameters(stage10.SCENARIOS[0])
    seen = {}
    expected_heston = {key: float(scenario_params["heston"][key])
                       for key in ("alpha", "b", "rho", "sigma")}

    def fake_build_grid(params, n_steps, **kwargs):
        seen["payoff"] = params["payoff"]
        seen["params"] = params
        assert "K1" not in params and "K2" not in params
        assert n_steps == stage10.COMMON["n_steps"]
        return SimpleNamespace(params=expected_heston)

    monkeypatch.setattr(stage10, "build_grid", fake_build_grid)
    calibration = {"S": np.array([[[99.0, 1.0], [101.0, 1.0]]]),
                   "V": np.array([[0.04, 0.05]])}
    stage10._calibration_grid(scenario_params, calibration, tmp_path)
    assert seen["payoff"] == "call"


def test_heston_grid_call_does_not_require_spread_strikes(tmp_path, monkeypatch):
    monkeypatch.setattr(heston_delta_grid, "heston_greeks",
                        lambda tau, spot, variance, *args: (
                            np.full_like(np.asarray(spot, dtype=float), 0.5),
                            np.full_like(np.asarray(spot, dtype=float), 0.01)))
    params = {**stage10.scenario_parameters(stage10.SCENARIOS[0]), "K": 100.0}
    params.pop("K1", None)
    params.pop("K2", None)
    grid = heston_delta_grid.build_grid(
        params, 1, x_range=(-0.1, 0.1), v_range=(0.0, 0.1),
        n_x=5, n_v=8, cache_dir=tmp_path / "grid", spacing="uniform")
    assert grid.payoff == "call"
    assert grid.strikes == (100.0,)


def test_heston_grid_rejects_unsupported_payoff_before_spread_strike_lookup():
    params = {"T": stage10.COMMON["T"], "K": 100.0,
              "heston": {"alpha": 1.0, "b": .04, "rho": -.7, "sigma": 2.0},
              "payoff": "european_call"}
    with pytest.raises(ValueError, match="payoff must be call or call_spread"):
        heston_delta_grid.build_grid(
            params, 1, x_range=(-.1, .1), v_range=(0.0, .1),
            n_x=5, n_v=8, cache_dir="unused-test-cache")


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


def _temporary_inventory_record(tmp_path):
    cfg = _config()
    checkpoint, config = _write_checkpoint(tmp_path, cfg)
    record = stage10.verify_checkpoint(checkpoint, config, seed=314159,
        target_eps=0.0, turnover_reg=0.0, baseline=True, selected_iteration=10)
    record["selection_record"] = {"source_kind": "synthetic_test"}
    return record, checkpoint, config


def _no_lineage_check(record, root):
    return None


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return path


def _synthetic_stage9d_lineage(tmp_path):
    cfg = _config(seed=314159, eps=0.0005, turnover=0.0)
    run_name = cfg["run_name"]
    cfg_path = _write_json(
        tmp_path / "results/heston_stage9/phase_d_cost_aware_training/training_runs"
        / run_name / "config.json", cfg)
    checkpoint_hash = "a" * 64
    config_hash = stage10.canonical_sha256(cfg)
    saved_config_hash = stage10.file_sha256(cfg_path)
    selected_iteration = 20
    selected_score = 1.234

    run_path = _write_json(
        tmp_path / "results/heston_stage9/phase_d_cost_aware_training/runs"
        / run_name / "run_manifest.json",
        {"run_name": run_name, "checkpoint_sha256": checkpoint_hash,
         "config_sha256": config_hash, "saved_config_sha256": saved_config_hash,
         "selected_iteration": selected_iteration,
         "selected_raw_validation_net_mse": selected_score})
    freeze_path = _write_json(
        tmp_path / "results/heston_stage9/phase_d_cost_aware_training"
        / "all_training_checkpoints_frozen.json",
        {"all_30_checkpoints_frozen": True,
         "runs": [{"run_name": run_name, "selected_iteration": selected_iteration,
                   "selected_raw_validation_net_mse": selected_score}]})

    record = {"run_name": run_name, "checkpoint_sha256": checkpoint_hash,
              "configuration_canonical_sha256": config_hash,
              "configuration": cfg, "selected_iteration": selected_iteration,
              "selection_record": {
                  "source_kind": "stage9d_run_and_freeze_manifests",
                  "run_manifest_path": stage10._relative(run_path, tmp_path),
                  "run_manifest_sha256": stage10.file_sha256(run_path),
                  "freeze_manifest_path": stage10._relative(freeze_path, tmp_path),
                  "freeze_manifest_sha256": stage10.file_sha256(freeze_path),
                  "expected_run_manifest_checkpoint_sha256": checkpoint_hash,
                  "expected_run_manifest_configuration_canonical_sha256": config_hash,
                  "saved_config_sha256": saved_config_hash,
              }}
    return record, run_path, freeze_path, cfg_path


def _synthetic_stage9b_lineage(tmp_path):
    selection_path = _write_json(tmp_path / "stage9b/selection.json", {
        "selected_update": 10, "test_used_for_selection": False,
        "checkpoint_round_trip_outputs_exact": True})
    history_path = _write_json(tmp_path / "stage9b/training_history.json", {
        "val_base_objective": [2.0, 1.0], "eval_iteration": [5, 10],
        "selected_checkpoint_iteration": 10})
    record = {"selected_iteration": 10, "selection_record": {
        "source_kind": "stage9b_selection_and_history",
        "path": stage10._relative(selection_path, tmp_path),
        "sha256": stage10.file_sha256(selection_path),
        "training_history_path": stage10._relative(history_path, tmp_path),
        "training_history_sha256": stage10.file_sha256(history_path),
    }}
    return record, selection_path, history_path


def _synthetic_preflight_plan():
    code_revision = {"git_commit": "a5e856618d190fa93cee2ff28d91c222dfe7edc9",
                     "source_sha256": {"runner.py": "1" * 64}}
    code_revision["revision_id"] = stage10._preflight_revision_id(code_revision)
    return {"schema_version": stage10.PREFLIGHT_SCHEMA_VERSION,
            "code_revision": code_revision,
            "checkpoint_count": 0, "checkpoints": [], "scenarios": [],
            "simulation_started": False, "test_data_accessed": False}


def test_stage10_valid_stage9d_lineage_passes(tmp_path):
    record, _, _, _ = _synthetic_stage9d_lineage(tmp_path)
    stage10._verify_checkpoint_selection_lineage(record, tmp_path)


def test_stage10_stage9d_lineage_rejects_modified_run_manifest(tmp_path):
    record, run_path, _, _ = _synthetic_stage9d_lineage(tmp_path)
    run_path.write_text(run_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="run manifest changed"):
        stage10._verify_checkpoint_selection_lineage(record, tmp_path)


def test_stage10_stage9d_lineage_rejects_modified_freeze_manifest(tmp_path):
    record, _, freeze_path, _ = _synthetic_stage9d_lineage(tmp_path)
    freeze_path.write_text(freeze_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="freeze manifest changed"):
        stage10._verify_checkpoint_selection_lineage(record, tmp_path)


def test_stage10_stage9d_lineage_rejects_modified_saved_configuration(tmp_path):
    record, _, _, config_path = _synthetic_stage9d_lineage(tmp_path)
    changed = json.loads(config_path.read_text(encoding="utf-8"))
    changed["lr"] = 0.25
    _write_json(config_path, changed)
    with pytest.raises(ValueError, match="saved config artifact changed"):
        stage10._verify_checkpoint_selection_lineage(record, tmp_path)


def test_stage10_stage9d_lineage_rejects_run_manifest_iteration_mismatch(tmp_path):
    record, run_path, _, _ = _synthetic_stage9d_lineage(tmp_path)
    run_manifest = json.loads(run_path.read_text(encoding="utf-8"))
    run_manifest["selected_iteration"] += 1
    _write_json(run_path, run_manifest)
    # Refresh the digest so verification reaches the semantic iteration check.
    record["selection_record"]["run_manifest_sha256"] = stage10.file_sha256(run_path)
    with pytest.raises(ValueError, match="run-manifest selected iteration differs"):
        stage10._verify_checkpoint_selection_lineage(record, tmp_path)


@pytest.mark.parametrize("mismatch", ["iteration", "validation_score"])
def test_stage10_stage9d_lineage_rejects_selection_mismatch(tmp_path, mismatch):
    record, _, freeze_path, _ = _synthetic_stage9d_lineage(tmp_path)
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    if mismatch == "iteration":
        frozen["runs"][0]["selected_iteration"] += 1
        expected_error = "selected iteration differs"
    else:
        frozen["runs"][0]["selected_raw_validation_net_mse"] += 0.1
        expected_error = "validation selection differs"
    _write_json(freeze_path, frozen)
    record["selection_record"]["freeze_manifest_sha256"] = stage10.file_sha256(freeze_path)
    with pytest.raises(ValueError, match=expected_error):
        stage10._verify_checkpoint_selection_lineage(record, tmp_path)


def test_stage10_valid_stage9b_lineage_passes(tmp_path):
    record, _, _ = _synthetic_stage9b_lineage(tmp_path)
    stage10._verify_checkpoint_selection_lineage(record, tmp_path)


def test_stage10_stage9b_lineage_rejects_modified_selection_record(tmp_path):
    record, selection_path, _ = _synthetic_stage9b_lineage(tmp_path)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selection["selected_update"] = 15
    _write_json(selection_path, selection)
    with pytest.raises(ValueError, match="selection record changed"):
        stage10._verify_checkpoint_selection_lineage(record, tmp_path)


def test_stage10_stage9b_lineage_rejects_modified_training_history(tmp_path):
    record, _, history_path = _synthetic_stage9b_lineage(tmp_path)
    history = json.loads(history_path.read_text(encoding="utf-8"))
    history["val_base_objective"][1] = 3.0
    _write_json(history_path, history)
    with pytest.raises(ValueError, match="training history changed"):
        stage10._verify_checkpoint_selection_lineage(record, tmp_path)


def test_stage10_stage9b_lineage_rejects_selected_iteration_mismatch(tmp_path):
    record, _, history_path = _synthetic_stage9b_lineage(tmp_path)
    record["selected_iteration"] = 5
    record["selection_record"]["training_history_selected_iteration"] = 5
    with pytest.raises(ValueError, match="selection iteration differs"):
        stage10._verify_checkpoint_selection_lineage(record, tmp_path)


def test_stage10_versioned_preflight_creation_preserves_historical_plan(tmp_path):
    out = tmp_path / "market_parameter_robustness"
    out.mkdir()
    historical_path = out / stage10.HISTORICAL_PREFLIGHT_FILENAME
    historical_bytes = b'{"schema_version":"deephedge.stage10.plan.v1"}\n'
    historical_path.write_bytes(historical_bytes)

    plan = _synthetic_preflight_plan()
    identity = stage10._save_preflight(plan, out)
    _, current_path, digest_path = stage10._plan_paths(out, plan)
    assert historical_path.read_bytes() == historical_bytes
    assert json.loads(current_path.read_text(encoding="utf-8")) == plan
    assert stage10.hashlib.sha256(current_path.read_bytes()).hexdigest() == digest_path.read_text().strip()
    assert identity["filename"] == current_path.name
    assert identity["schema_version"] == stage10.PREFLIGHT_SCHEMA_VERSION


def test_stage10_repeated_identical_versioned_preflight_is_strict_and_idempotent(tmp_path):
    out = tmp_path / "market_parameter_robustness"
    plan = _synthetic_preflight_plan()
    first_identity = stage10._save_preflight(plan, out)
    _, plan_path, digest_path = stage10._plan_paths(out, plan)
    before = (plan_path.read_bytes(), digest_path.read_bytes())
    second_identity = stage10._save_preflight(plan, out)
    assert (plan_path.read_bytes(), digest_path.read_bytes()) == before
    assert second_identity == first_identity


def test_stage10_each_code_revision_gets_its_own_preflight_filename(tmp_path):
    out = tmp_path / "market_parameter_robustness"
    old_plan = _synthetic_preflight_plan()
    stage10._save_preflight(old_plan, out)
    old_paths = stage10._plan_paths(out, old_plan)
    old_bytes = (old_paths[1].read_bytes(), old_paths[2].read_bytes())

    new_plan = _synthetic_preflight_plan()
    new_plan["code_revision"]["source_sha256"]["runner.py"] = "2" * 64
    new_plan["code_revision"]["revision_id"] = stage10._preflight_revision_id(new_plan["code_revision"])
    stage10._save_preflight(new_plan, out)
    new_paths = stage10._plan_paths(out, new_plan)
    assert old_paths[1] != new_paths[1]
    assert (old_paths[1].read_bytes(), old_paths[2].read_bytes()) == old_bytes
    assert new_paths[1].is_file() and new_paths[2].is_file()


def test_stage10_preflight_cli_accepts_a_fresh_output_directory(tmp_path, monkeypatch):
    out = tmp_path / "fresh_stage10_run"
    plan = _synthetic_preflight_plan()
    monkeypatch.setattr(stage10, "build_preflight", lambda: plan)
    stage10.main(["--preflight", "--output-dir", str(out)])
    _, plan_path, digest_path = stage10._plan_paths(out, plan)
    assert plan_path.is_file() and digest_path.is_file()
    assert not (out / "experiment_manifest.json").exists()


def test_stage10_versioned_preflight_refuses_changed_current_field(tmp_path):
    out = tmp_path / "market_parameter_robustness"
    plan = _synthetic_preflight_plan()
    stage10._save_preflight(plan, out)
    changed = {**plan, "checkpoint_count": 1}
    with pytest.raises(ValueError, match="differs from the validated inventory"):
        stage10._save_preflight(changed, out)


@pytest.mark.parametrize("problem", ["missing", "bad_hash"])
def test_stage10_run_mode_requires_current_plan_and_valid_digest(tmp_path, monkeypatch, problem):
    out = tmp_path / "market_parameter_robustness"
    out.mkdir()
    historical = out / stage10.HISTORICAL_PREFLIGHT_FILENAME
    historical.write_bytes(b'{"schema_version":"deephedge.stage10.plan.v1"}\n')
    plan = _synthetic_preflight_plan()
    monkeypatch.setattr(stage10, "build_preflight", lambda root: plan)
    if problem == "bad_hash":
        stage10._save_preflight(plan, out)
        _, _, digest_path = stage10._plan_paths(out, plan)
        digest_path.write_text("0" * 64 + "\n")
        expected = "SHA-256 mismatch"
    else:
        expected = "current Stage 10 preflight plan is missing"
    monkeypatch.setattr(stage10, "_new_manifest",
                        lambda *a, **k: pytest.fail("run must stop before creating its manifest"))
    with pytest.raises((FileNotFoundError, ValueError), match=expected):
        stage10._run_experiment(root=tmp_path, out=out)
    assert not (out / "experiment_manifest.json").exists()


def test_stage10_run_manifest_records_exact_preflight_identity(tmp_path, monkeypatch):
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text("{}", encoding="utf-8")
    plan = _synthetic_preflight_plan()
    plan_filename = stage10._current_preflight_filename(plan)
    identity = {"path": f"results/heston_stage10/market_parameter_robustness/{plan_filename}",
                "filename": plan_filename,
                "schema_version": stage10.PREFLIGHT_SCHEMA_VERSION,
                "code_revision": plan["code_revision"],
                "sha256": "a" * 64}
    monkeypatch.setattr(stage10, "_git_revision", lambda root: {
        "commit": "a5e856618d190fa93cee2ff28d91c222dfe7edc9", "worktree_clean": True,
        "status_porcelain": "", "worktree_diff_sha256": None})
    monkeypatch.setattr(stage10, "_code_revision", lambda root: {"runner.py": "1" * 64})
    manifest = stage10._new_manifest([], freeze_path, tmp_path, tmp_path, identity)
    assert manifest["preflight_plan"] == identity


def test_stage10_checkpoint_hash_rechecked_immediately_before_load(tmp_path, monkeypatch):
    record, checkpoint, config = _temporary_inventory_record(tmp_path)
    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed after inventory")
    calls = {"torch_load": 0, "model_build": 0}

    def forbidden_load(*args, **kwargs):
        calls["torch_load"] += 1
        raise AssertionError("weights must not be deserialized after a hash mismatch")

    def forbidden_model(*args, **kwargs):
        calls["model_build"] += 1
        raise AssertionError("model must not be built after a hash mismatch")

    monkeypatch.setattr(stage10.torch, "load", forbidden_load)
    monkeypatch.setattr(stage10, "_model_from_config", forbidden_model)
    with pytest.raises(ValueError, match="checkpoint hash/size changed"):
        stage10._load_policy_model(record, root=tmp_path, lineage_verifier=_no_lineage_check)
    assert calls == {"torch_load": 0, "model_build": 0}


def test_stage10_config_hash_rechecked_immediately_before_load(tmp_path, monkeypatch):
    record, checkpoint, config = _temporary_inventory_record(tmp_path)
    changed_config = {**record["configuration"], "lr": 0.125}
    config.write_text(yaml.safe_dump(changed_config), encoding="utf-8")
    # Model the case where the file digest is updated elsewhere but its canonical
    # identity still must match the frozen inventory.
    record["configuration_sha256"] = stage10.file_sha256(config)
    calls = {"torch_load": 0, "model_build": 0}

    def forbidden(*args, **kwargs):
        calls["torch_load"] += 1
        raise AssertionError("weights must not be deserialized after a config mismatch")

    monkeypatch.setattr(stage10.torch, "load", forbidden)
    monkeypatch.setattr(stage10, "_model_from_config", lambda *a, **k: calls.__setitem__("model_build", 1))
    with pytest.raises(ValueError, match="canonical config hash changed"):
        stage10._load_policy_model(record, root=tmp_path, lineage_verifier=_no_lineage_check)
    assert calls == {"torch_load": 0, "model_build": 0}


def test_stage10_loads_the_same_checkpoint_bytes_that_were_verified(tmp_path, monkeypatch):
    record, checkpoint, config = _temporary_inventory_record(tmp_path)
    verified_bytes = checkpoint.read_bytes()
    original_load = torch.load
    loaded_sha = {}

    def replace_path_then_load(buffer, *args, **kwargs):
        loaded_bytes = buffer.read()
        loaded_sha["sha256"] = stage10.hashlib.sha256(loaded_bytes).hexdigest()
        checkpoint.write_bytes(b"replacement after verification")
        return original_load(io.BytesIO(loaded_bytes), *args, **kwargs)

    monkeypatch.setattr(stage10.torch, "load", replace_path_then_load)
    model, verification = stage10._load_policy_model(
        record, root=tmp_path, lineage_verifier=_no_lineage_check)
    assert loaded_sha["sha256"] == record["checkpoint_sha256"]
    assert verification["status"] == "loaded"
    assert len(model.state_dict()) > 0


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
                           "transitions": [{"state": "planned"}]}, "data_access_events": [],
        "checkpoints": [{"checkpoint_sha256": str(i)} for i in range(35)],
        "git": {"commit": "test"}, "code_revision": {"runner": "a" * 64},
        "stage9d_freeze_manifest": {"path": "freeze.json", "sha256": "b" * 64},
        "data_use_attestations": {
            "calibration_used_only_for_calibration_and_delta_grid_construction_validation": True,
            "calibration_never_used_for_final_test_performance_metrics": True,
            "test_never_used_for_calibration_pricing_grid_selection_checkpoint_selection_or_training": True,
            "test_generated_only_after_provenance_and_calibration_records_persisted": True,
            "test_access_recorded_before_generation_starts": True,
        },
        "scenarios": [{**stage10.scenario_parameters(s), "calibration_data": {
            "path": f"calibration_{s['scenario_id']}.npz", "file_sha256": "c" * 64,
            "arrays": {"S": {"sha256": "d" * 64}, "V": {"sha256": "e" * 64}}}}
            for s in stage10.SCENARIOS]}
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
        assert observed["manifest_at_generation"]["scenarios"]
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
    assert all(value is True for key, value in saved["data_use_attestations"].items()
               if key != "control_flow_basis")


def test_stage10_test_generation_requires_persisted_data_use_attestations(tmp_path):
    manifest = _evaluation_manifest()
    manifest["data_use_attestations"][
        "test_never_used_for_calibration_pricing_grid_selection_checkpoint_selection_or_training"] = False
    manifest_path = tmp_path / "manifest.json"
    stage10._atomic_json(manifest_path, manifest)
    called = {"simulation": False}

    def forbidden_simulation(*args, **kwargs):
        called["simulation"] = True
        raise AssertionError("simulation must not start if attestations fail")

    with pytest.raises(RuntimeError, match="attestations are absent or false"):
        stage10._generate_and_persist_test_dataset(
            manifest, scenario_id="baseline", params={}, rng=np.random.default_rng(3),
            rng_metadata={"role": "test"}, path=tmp_path / "test.npz",
            manifest_path=manifest_path, simulation_fn=forbidden_simulation)
    assert not called["simulation"]
    assert not json.loads(manifest_path.read_text())["status"]["test_data_accessed"]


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


def test_stage10_failure_inventories_hashes_sizes_and_incomplete_files(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    normal = out / "metrics.json"
    normal.write_text("partial metrics", encoding="utf-8")
    temp = out / ".metrics.json.abcd.tmp"
    temp.write_bytes(b"unfinished")
    archive = out / "data" / "case" / "test.npz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"partial archive")
    manifest_path = out / "experiment_manifest.json"
    manifest = _evaluation_manifest()
    stage10._atomic_json(manifest_path, manifest)

    stage10._record_failure(manifest, manifest_path,
        RuntimeError("injected evaluation failure"), stage="evaluation", root=tmp_path)
    failed = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert failed["status"]["current"] == "failed"
    assert failed["failure"]["stage"] == "evaluation"
    assert failed["failure"]["exception_type"] == "RuntimeError"
    entries = {Path(item["path"]).name: item for item in failed["failure"]["artifact_inventory"]}
    for path in (normal, temp, archive):
        item = entries[path.name]
        assert item["size_bytes"] == path.stat().st_size
        assert item["sha256"] == stage10.file_sha256(path)
    assert entries[normal.name]["status"] == "unregistered_or_incomplete_output"
    assert entries[temp.name]["status"] == "incomplete_temporary_artifact"
    assert entries[archive.name]["status"] == "incomplete_or_unregistered_archive"


def test_stage10_failure_inventory_records_unreadable_artifact(tmp_path, monkeypatch):
    out = tmp_path / "run"
    out.mkdir()
    unreadable = out / "unreadable.bin"
    unreadable.write_bytes(b"data")
    manifest_path = out / "experiment_manifest.json"
    manifest = _evaluation_manifest()
    stage10._atomic_json(manifest_path, manifest)
    original_hash = stage10.file_sha256

    def fail_selected(path):
        if Path(path) == unreadable:
            raise PermissionError("synthetic read denial")
        return original_hash(path)

    monkeypatch.setattr(stage10, "file_sha256", fail_selected)
    stage10._record_failure(manifest, manifest_path, RuntimeError("injected"),
                            stage="evaluation", root=tmp_path)
    failed = json.loads(manifest_path.read_text(encoding="utf-8"))
    item = next(x for x in failed["failure"]["artifact_inventory"]
                if Path(x["path"]).name == unreadable.name)
    assert item["status"] == "unreadable_or_incomplete"
    assert item["size_bytes"] == unreadable.stat().st_size
    assert item["sha256"] is None
    assert "synthetic read denial" in item["error"]


@pytest.mark.parametrize("state", ["failed", "reporting_completed"])
def test_stage10_refuses_resume_or_overwrite_and_preserves_existing_run(tmp_path, monkeypatch, state):
    out = tmp_path / "market_parameter_robustness"
    out.mkdir()
    prior = out / "experiment_manifest.json"
    prior.write_text(json.dumps({"status": {"current": state}}), encoding="utf-8")
    sentinel = out / "existing-output.bin"
    sentinel.write_bytes(b"preserve me")
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    monkeypatch.setattr(stage10, "build_preflight", lambda *a, **k: pytest.fail("must refuse before planning"))
    with pytest.raises(FileExistsError, match="refusing automatic resume/overwrite"):
        stage10._run_experiment(root=tmp_path, out=out)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before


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
