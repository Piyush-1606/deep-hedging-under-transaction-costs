"""Minimal package and default-configuration smoke test."""

from pathlib import Path

import deephedge
import yaml


def test_package_imports_and_default_config_loads():
    assert deephedge.__doc__
    config_path = Path(__file__).parents[1] / "configs" / "default.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert config["n_steps"] == 30
    assert config["n_train_paths"] == "TODO"
    assert config["n_val_paths"] == "TODO"
    assert config["n_test_paths"] == "TODO"
