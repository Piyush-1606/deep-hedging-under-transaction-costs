"""Configuration-only tests for Stage 9D orchestration; no model is trained."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_heston_stage9d_cost_aware.py"
_SPEC = importlib.util.spec_from_file_location("run_heston_stage9d_cost_aware", _SCRIPT_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load Stage 9D runner from {_SCRIPT_PATH}")
stage9d = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(stage9d)


def _make_stage9b_tree(root: Path):
    root.mkdir(parents=True)
    base = {
        "seeds": list(stage9d.EXPECTED_SEEDS),
        "n_train_paths": 2000, "n_val_paths": 1000, "n_test_paths": 2000,
        "n_steps": 30, "n_substeps": 16, "T": 30 / 365,
        "s0": 100.0, "strike": 100.0, "p0": 1.6918339251104015,
        "payoff": "call", "integral_rule": "left", "cost_eps": 0.0,
        "risk": "mse", "optimizer": "Adam", "lr": .005,
        "batch_size": 256, "n_iters": 500, "eval_every": 10,
        "normalization": "layernorm", "output_scale": [1., 25.],
        "recurrent_scale": [1., 25.], "position_reg": 0., "turnover_reg": 0.,
        "regularization_scale": [1., 25.], "torch_num_threads": 1,
        "device": "cpu", "heston": {"alpha": 1., "b": .04, "rho": -.7,
                                       "sigma": 2., "v0": .04},
    }
    (root / "config.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    for seed in stage9d.EXPECTED_SEEDS:
        seed_dir = root / f"seed_{seed}"
        (seed_dir / "A_baseline").mkdir(parents=True)
        train_s = np.full((2000, 31, 2), float(seed), dtype=np.float32)
        train_v = np.full((2000, 31), .04, dtype=np.float64)
        val_s = np.full((1000, 31, 2), float(seed + 1), dtype=np.float32)
        val_v = np.full((1000, 31), .04, dtype=np.float64)
        np.savez_compressed(seed_dir / "train_validation_paths.npz",
                            S_train=train_s, V_train=train_v, S_val=val_s, V_val=val_v)
        (seed_dir / "data_fingerprints.json").write_text(json.dumps({
            "train": {"S": stage9d._sha256(train_s), "V": stage9d._sha256(train_v)},
            "validation": {"S": stage9d._sha256(val_s), "V": stage9d._sha256(val_v)},
            "test": {"S": "not-read-test-fingerprint", "V": "not-read-test-fingerprint"},
        }), encoding="utf-8")
        baseline_cfg = {**base, "run_name": f"seed_{seed}_A_baseline", "seed": seed}
        (seed_dir / "A_baseline" / "config.yaml").write_text(
            yaml.safe_dump(baseline_cfg), encoding="utf-8")
        (seed_dir / "A_baseline" / "selection.json").write_text(json.dumps({
            "selected_update": 430, "criterion": "minimum raw full-pool validation MSE"
        }), encoding="utf-8")
        (seed_dir / "A_baseline" / "seeds.json").write_text(json.dumps({
            "root_seed": seed,
            "train": {"seed": seed, "stream": "train", "stream_id": 0},
            "validation": {"seed": seed, "stream": "val", "stream_id": 1},
            "test": {"seed": seed, "stream": "test", "stream_id": 2},
        }), encoding="utf-8")
        ckpt = root / "checkpoints" / baseline_cfg["run_name"]
        ckpt.mkdir(parents=True)
        model = stage9d._baseline_architecture(baseline_cfg)
        torch.save({"iteration": 430, "config": baseline_cfg,
                    "model_state_dict": model.state_dict(), "w": None}, ckpt / "best.pt")
    return base


def test_stage9d_plan_creates_30_unique_configs_and_exact_matrix(tmp_path, monkeypatch):
    source = tmp_path / "phase_b_regularization"
    _make_stage9b_tree(source)
    loaded = []
    original_load = stage9d.np.load

    def track_np_load(path, *args, **kwargs):
        path_text = str(path).lower()
        loaded.append(path_text)
        assert "test_paths.npz" not in path_text
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(stage9d.np, "load", track_np_load)
    plan = stage9d.build_experiment_plan(source)

    assert len(plan["runs"]) == 30
    assert [x["seed"] for x in plan["seeds"]] == list(stage9d.EXPECTED_SEEDS)
    assert len({run["run_name"] for run in plan["runs"]}) == 30
    assert len({run["checkpoint_path"] for run in plan["runs"]}) == 30
    assert len({run["training_history_path"] for run in plan["runs"]}) == 30
    assert len(loaded) == 5
    for run in plan["runs"]:
        assert run["target_cost_eps"] in (.0005, .001, .0025)
        assert run["config"]["cost_eps"] == run["target_cost_eps"]
        assert run["config"]["checkpoint_selection"] == "raw_validation_mse"
        assert run["config"]["risk"] == "mse"
        assert run["config"]["n_iters"] == 500
        assert run["config"]["lr_scheduler"] is None
        assert run["config"]["grad_clip_norm"] is None
        if run["policy"] == "unregularized":
            assert run["position_reg"] == 0 and run["turnover_reg"] == 0
        else:
            assert run["position_reg"] == 0 and run["turnover_reg"] == .01
        seed_record = next(x for x in plan["seeds"] if x["seed"] == run["seed"])
        assert run["train_validation_archive"] == seed_record["train_validation_archive"]
    for record in plan["seeds"]:
        assert Path(record["baseline_checkpoint"]).is_file()
        assert record["test_data_opened_during_plan"] is False
        assert record["baseline_verification"]["architecture_state_load_verified"] is True
        assert len(record["baseline_verification"]["checkpoint_sha256"]) == 64
        assert len(record["baseline_verification"]["config_sha256"]) == 64


def test_stage9d_dry_run_writes_configs_without_training_or_test_access(tmp_path, monkeypatch):
    source = tmp_path / "phase_b_regularization"
    _make_stage9b_tree(source)
    output = tmp_path / "phase_d_cost_aware_training"
    plan = stage9d.build_experiment_plan(source)
    stage9d._write_dry_run_plan(plan, output)

    configs = list((output / "run_configs").glob("*.yaml"))
    validation = json.loads((output / "dry_run_validation.json").read_text(encoding="utf-8"))
    assert len(configs) == 30
    assert validation["dry_run_only"] and validation["training_started"] is False
    assert validation["test_archive_loaded"] is False
    assert validation["all_baseline_checkpoints_exist"]
    stage9d._validate_existing_plan(plan, output)

    # Rewriting the same planned state is safe and idempotent; completed states are protected separately.
    stage9d._write_dry_run_plan(plan, output)
    assert json.loads((output / "experiment_status.json").read_text())["state"] == "planned"


def test_stage9d_rejects_baseline_checkpoint_config_mismatch(tmp_path):
    source = tmp_path / "phase_b_regularization"
    _make_stage9b_tree(source)
    ckpt = source / f"checkpoints/seed_{stage9d.EXPECTED_SEEDS[0]}_A_baseline/best.pt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    payload["config"]["seed"] = 999
    torch.save(payload, ckpt)
    with pytest.raises(ValueError, match="checkpoint config does not match"):
        stage9d.build_experiment_plan(source)


def test_stage9d_rejects_baseline_state_incompatible_with_architecture(tmp_path):
    source = tmp_path / "phase_b_regularization"
    _make_stage9b_tree(source)
    ckpt = source / f"checkpoints/seed_{stage9d.EXPECTED_SEEDS[0]}_A_baseline/best.pt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    payload["model_state_dict"] = {"wrong": torch.zeros(1)}
    torch.save(payload, ckpt)
    with pytest.raises(ValueError, match="incompatible with expected architecture"):
        stage9d.build_experiment_plan(source)


def test_metrics_include_instrument_cost_turnover_and_generalization():
    S = np.array([[[100., 10.], [101., 11.], [103., 12.]],
                  [[100., 10.], [99., 11.], [98., 13.]],
                  [[100., 10.], [102., 12.], [104., 14.]]])
    delta = np.array([[[1., 2.], [2., 1.]],
                      [[0., 1.], [1., 3.]],
                      [[2., 0.], [1., 2.]]])
    Z = np.array([2., 1., 3.])
    metrics, arrays = stage9d._metrics(S, delta, Z, 1.5, .01)
    assert metrics["stock_cost_distribution"]["mean"] == pytest.approx(arrays["stock_cost"].mean())
    assert metrics["variance_swap_cost_distribution"]["mean"] == pytest.approx(arrays["variance_swap_cost"].mean())
    assert metrics["turnover_stock_distribution"]["mean"] == pytest.approx(arrays["turnover_stock"].mean())
    assert metrics["turnover_variance_swap_distribution"]["mean"] == pytest.approx(arrays["turnover_variance_swap"].mean())
    assert metrics["turnover_total_distribution"]["mean"] == pytest.approx(arrays["turnover_total"].mean())
    assert np.allclose(arrays["stock_cost"] + arrays["variance_swap_cost"], arrays["cost"])
    generalization = stage9d._generalization_metrics(1.0, 2.0, 2.5)
    assert generalization["absolute_validation_test_mse_gap"] == pytest.approx(.5)
    assert generalization["relative_validation_test_mse_gap"] == pytest.approx(.25)
    assert "validation_net_mse_at_evaluation_cost" in generalization["relative_gap_denominator"]


def test_evaluation_writer_emits_aggregate_tables_report_and_completion_manifest(tmp_path):
    S = np.array([[[100., 10.], [101., 11.], [103., 12.]],
                  [[100., 10.], [99., 11.], [98., 13.]],
                  [[100., 10.], [102., 12.], [104., 14.]]])
    Z = np.array([2., 1., 3.])
    policies = [("frictionless_baseline", 0., 0.),
                *((policy, epsilon, reg) for epsilon in (.0005, .001, .0025)
                  for policy, reg in (("unregularized", 0.), ("turnover_001", .01)))]
    rows = []
    for seed in stage9d.EXPECTED_SEEDS:
        for policy, target_eps, turnover_reg in policies:
            delta = np.full((3, 2, 2), .1 + target_eps + turnover_reg, dtype=float)
            for eval_eps in stage9d.EVALUATION_EPSILONS:
                metrics, arrays = stage9d._metrics(S, delta, Z, 1.5, eval_eps)
                metrics.update(stage9d._generalization_metrics(1., 1.1, metrics["net_mse"]))
                rows.append({"seed": seed, "policy": policy, "target_training_epsilon": target_eps,
                             "evaluation_epsilon": eval_eps, "turnover_reg": turnover_reg,
                             "selected_iteration": 10, "best_raw_validation_net_mse": 1.,
                             "metrics": metrics, "arrays": arrays})
    plan = {"seeds": [{"seed": s} for s in stage9d.EXPECTED_SEEDS]}
    output = tmp_path / "evaluation_attempt"
    stage9d._save_evaluation(rows, plan, output)
    manifest = stage9d._verify_evaluation_directory(output)
    assert manifest["evaluation_rows"] == 105 and manifest["paired_comparison_rows"] == 90
    assert not (output / "report.md").exists()  # Reporting is a separate lifecycle phase.
    stage9d._complete_report(plan, output)
    report = (output / "report.md").read_text(encoding="utf-8")
    final_manifest = json.loads((output / "evaluation_manifest.json").read_text())
    assert "Five-seed aggregate results" in report
    assert "Paired net-MSE differences" in report
    assert final_manifest["report_written"]
    assert stage9d._file_sha256(output / "report.md") == final_manifest["report_sha256"]


def test_partial_training_failure_is_recorded_and_does_not_evaluate(tmp_path, monkeypatch):
    monkeypatch.setattr(stage9d, "OUT", tmp_path)
    monkeypatch.setattr(stage9d, "RUN_STATUS", tmp_path / "experiment_status.json")
    monkeypatch.setattr(stage9d, "EVALUATION_DIR", tmp_path / "evaluation")
    (tmp_path / "experiment_status.json").write_text(json.dumps({"state": "planned"}))
    monkeypatch.setattr(stage9d, "train_all", lambda plan: (_ for _ in ()).throw(RuntimeError("injected failure")))
    monkeypatch.setattr(stage9d, "evaluate_after_training", lambda *args: pytest.fail("must not evaluate"))
    with pytest.raises(RuntimeError, match="injected failure"):
        stage9d._run_experiment({"runs": []})
    status = json.loads((tmp_path / "experiment_status.json").read_text())
    assert status["state"] == "failed" and status["phase"] == "training"


def test_evaluation_recovery_reuses_frozen_training_and_completes_report(tmp_path, monkeypatch):
    monkeypatch.setattr(stage9d, "OUT", tmp_path)
    monkeypatch.setattr(stage9d, "RUN_STATUS", tmp_path / "experiment_status.json")
    monkeypatch.setattr(stage9d, "EVALUATION_DIR", tmp_path / "evaluation")
    (tmp_path / "all_training_checkpoints_frozen.json").write_text("{}")
    (tmp_path / "experiment_status.json").write_text(json.dumps({"state": "failed", "phase": "evaluation"}))
    monkeypatch.setattr(stage9d, "_load_frozen_completed", lambda plan: [{"run_name": "complete"}])
    monkeypatch.setattr(stage9d, "train_all", lambda *args: pytest.fail("recovery must not retrain"))
    calls = {"eval": 0, "report": 0}
    def fail_evaluation(*args):
        calls["eval"] += 1
        raise RuntimeError("injected partial evaluation failure")
    monkeypatch.setattr(stage9d, "evaluate_after_training", fail_evaluation)

    def save_fake(results, plan, output):
        output.mkdir(parents=True)
        (output / "evaluation_manifest.json").write_text(json.dumps({"report_written": False}))

    def verify_fake(directory):
        return json.loads((directory / "evaluation_manifest.json").read_text())

    def report_fake(plan, directory):
        calls["report"] += 1
        (directory / "report.md").write_text("complete")
        (directory / "evaluation_manifest.json").write_text(json.dumps({"report_written": True,
                                                                        "report_sha256": stage9d._file_sha256(directory / "report.md")}))

    monkeypatch.setattr(stage9d, "_save_evaluation", save_fake)
    monkeypatch.setattr(stage9d, "_verify_evaluation_directory", verify_fake)
    monkeypatch.setattr(stage9d, "_complete_report", report_fake)
    with pytest.raises(RuntimeError, match="partial evaluation"):
        stage9d._run_experiment({"runs": []})
    failed = json.loads((tmp_path / "experiment_status.json").read_text())
    assert failed["state"] == "failed" and failed["phase"] == "evaluation"
    # A second attempt reuses the frozen checkpoint set and succeeds without training.
    monkeypatch.setattr(stage9d, "evaluate_after_training", lambda *args: calls.__setitem__("eval", calls["eval"] + 1) or [])
    stage9d._run_experiment({"runs": []})
    status = json.loads((tmp_path / "experiment_status.json").read_text())
    assert status["state"] == "reporting_completed"
    assert calls == {"eval": 2, "report": 1}


def test_completed_experiment_plan_is_protected(tmp_path):
    source = tmp_path / "phase_b_regularization"
    _make_stage9b_tree(source)
    output = tmp_path / "phase_d_cost_aware_training"
    plan = stage9d.build_experiment_plan(source)
    stage9d._write_dry_run_plan(plan, output)
    (output / "experiment_status.json").write_text(json.dumps({"state": "reporting_completed"}))
    with pytest.raises(FileExistsError, match="complete"):
        stage9d._validate_existing_plan(plan, output)


def test_reporting_failure_never_marks_experiment_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(stage9d, "OUT", tmp_path)
    monkeypatch.setattr(stage9d, "RUN_STATUS", tmp_path / "experiment_status.json")
    monkeypatch.setattr(stage9d, "EVALUATION_DIR", tmp_path / "evaluation")
    frozen = tmp_path / "all_training_checkpoints_frozen.json"
    frozen.write_text("{}")
    (tmp_path / "experiment_status.json").write_text(json.dumps({"state": "evaluation_completed"}))
    stage9d.EVALUATION_DIR.mkdir()
    (stage9d.EVALUATION_DIR / "evaluation_manifest.json").write_text(json.dumps({"report_written": False}))
    monkeypatch.setattr(stage9d, "_load_frozen_completed", lambda plan: [{"run_name": "complete"}])
    monkeypatch.setattr(stage9d, "_verify_evaluation_directory", lambda directory: {"report_written": False})
    monkeypatch.setattr(stage9d, "_complete_report", lambda *args: (_ for _ in ()).throw(RuntimeError("report failed")))
    with pytest.raises(RuntimeError, match="report failed"):
        stage9d._run_experiment({"runs": []})
    status = json.loads((tmp_path / "experiment_status.json").read_text())
    assert status["state"] == "failed" and status["phase"] == "reporting"


def test_partial_training_outputs_are_preserved_for_explicit_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(stage9d, "OUT", tmp_path)
    name = "seed_314159_eps_0p0005_unregularized"
    run = {"run_name": name,
           "checkpoint_path": str(tmp_path / "checkpoints" / name / "best.pt"),
           "training_history_path": str(tmp_path / "training_runs" / name / "history.json")}
    paths = stage9d._run_paths(run, tmp_path)
    paths["checkpoint_dir"].mkdir(parents=True)
    (paths["checkpoint_dir"] / "best.pt").write_bytes(b"partial checkpoint")
    paths["result_dir"].mkdir(parents=True)
    (paths["result_dir"] / "config.json").write_text("partial")
    stage9d._quarantine_incomplete_run(run, tmp_path)
    assert not paths["checkpoint_dir"].exists()
    assert not paths["result_dir"].exists()
    archived = list((tmp_path / "failed_attempts" / name).glob("*"))
    assert len(archived) == 1
    assert (archived[0] / "checkpoint_dir" / "best.pt").read_bytes() == b"partial checkpoint"
    assert (archived[0] / "result_dir" / "config.json").read_text() == "partial"
