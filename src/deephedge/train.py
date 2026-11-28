"""Finite-sample training for deep-hedging strategies.

Paths are sampled with replacement from a fixed pre-simulated training pool.
Validation always uses the complete, separate validation pool under eval mode
and no gradients. The CVaR threshold starts at the empirical alpha-quantile of
initial training losses (a project choice). Iteration counts are configurable
and intentionally do not reproduce the paper's iteration counts.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from deephedge.portfolio import terminal_pnl_breakdown
from deephedge.risk import cvar_objective, entropic_objective, mean_squared_loss


def _tensor(value: Any, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(value), device=device, dtype=dtype)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, torch.dtype):
        return str(value)
    return value


def _pnl(model, S, features, Z, p0, eps):
    delta = model(features)
    return terminal_pnl_breakdown(S, delta, Z, p0, eps)["pnl"]


def _objective(pnl: torch.Tensor, risk: str, *, w=None, alpha=.5, lam=1.):
    if risk == "cvar":
        if w is None:
            raise ValueError("CVaR objective requires trainable w")
        return cvar_objective(-pnl, w, alpha)
    if risk == "entropic":
        return entropic_objective(pnl, lam)
    if risk == "mse":
        return mean_squared_loss(pnl)
    raise ValueError("cfg.risk must be 'cvar', 'entropic', or 'mse'")


@torch.no_grad()
def validation_objective(model, S, features, Z, cfg, w=None) -> float:
    """Evaluate full-pool objective without changing parameters or BN stats."""
    was_training = model.training
    model.eval()
    pnl = _pnl(model, S, features, Z, 0.0 if cfg["risk"] in ("cvar", "entropic")
               else cfg.get("p0", 0.0), cfg.get("cost_eps", 0.0))
    objective = _objective(
        pnl, cfg["risk"], w=w, alpha=float(cfg.get("cvar_alpha", .5)),
        lam=float(cfg.get("lam", cfg.get("lambda", 1.0))),
    )
    model.train(was_training)
    return float(objective.item())


def load_checkpoint(path: str | Path, model: nn.Module, *, map_location="cpu"):
    """Load a training checkpoint into ``model`` and return its saved payload."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return payload


def train(model, S_train, features_train, Z_train, S_val, features_val, Z_val, cfg):
    """Train on fixed paths and return ``(best_model, best_w, history)``.

    Required config keys are ``risk``, ``n_iters``, ``eval_every`` and ``seed``.
    Optional keys include ``batch_size``, ``lr``, ``cost_eps``, ``p0``,
    ``cvar_alpha``, ``lam``, ``run_name``, ``results_dir`` and
    ``checkpoints_dir``. Computation is CPU by default. Reproducibility is
    conditional on the caller supplying the same initialized model; ``seed``
    controls NumPy/PyTorch randomness used within training.
    """
    cfg = dict(cfg)
    risk = str(cfg["risk"])
    if risk not in {"cvar", "entropic", "mse"}:
        raise ValueError("cfg.risk must be 'cvar', 'entropic', or 'mse'")
    n_iters = int(cfg["n_iters"]); eval_every = int(cfg["eval_every"])
    batch_size = int(cfg.get("batch_size", 256)); lr = float(cfg.get("lr", .005))
    if n_iters <= 0 or eval_every <= 0 or batch_size < 2 or lr <= 0:
        raise ValueError("n_iters/eval_every/lr must be positive and batch_size at least two")
    if risk == "mse" and "p0" not in cfg:
        raise ValueError("MSE training requires cfg.p0")
    seed = cfg.get("seed")
    if seed is not None:
        seed = int(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    torch.set_num_threads(int(cfg.get("torch_num_threads", 1)))
    device = torch.device(cfg.get("device", "cpu"))
    model.to(device=device)
    param = next(model.parameters())
    dtype = param.dtype
    S_train = _tensor(S_train, device=device, dtype=dtype)
    features_train = _tensor(features_train, device=device, dtype=dtype)
    Z_train = _tensor(Z_train, device=device, dtype=dtype)
    S_val = _tensor(S_val, device=device, dtype=dtype)
    features_val = _tensor(features_val, device=device, dtype=dtype)
    Z_val = _tensor(Z_val, device=device, dtype=dtype)
    if S_train.shape[0] != features_train.shape[0] or S_train.shape[0] != Z_train.shape[0]:
        raise ValueError("training path arrays must have the same number of paths")
    if S_val.shape[0] != features_val.shape[0] or S_val.shape[0] != Z_val.shape[0]:
        raise ValueError("validation path arrays must have the same number of paths")
    if S_train.shape[0] < 2 or S_val.shape[0] < 1:
        raise ValueError("training needs >=2 paths and validation needs >=1 path")

    w = None
    if risk == "cvar":
        with torch.no_grad():
            model.eval()
            initial = _pnl(model, S_train, features_train, Z_train, 0.0,
                           float(cfg.get("cost_eps", 0.0)))
            alpha = float(cfg.get("cvar_alpha", .5))
            w = nn.Parameter(torch.quantile(-initial, alpha).detach().clone())
    optimizer_params = list(model.parameters()) + ([w] if w is not None else [])
    optimizer = torch.optim.Adam(optimizer_params, lr=lr)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed if seed is not None else torch.seed())

    run_name = str(cfg.get("run_name", "run"))
    ckpt_dir = Path(cfg.get("checkpoints_dir", "checkpoints")) / run_name
    result_dir = Path(cfg.get("results_dir", "results")) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    history = {"torch_version": torch.__version__, "config": _jsonable(cfg),
               "train_loss": [], "val_objective": [], "eval_iteration": [],
               "w": [], "w_grad": [], "wall_time": []}

    def payload(iteration, best_val):
        return {"iteration": iteration, "best_val_objective": best_val,
                "model_state_dict": {k: v.detach().cpu().clone() for k,v in model.state_dict().items()},
                "w": None if w is None else float(w.detach().cpu()),
                "config": _jsonable(cfg), "torch_version": torch.__version__}

    # Use epoch wall time here because Windows' performance counter can jump
    # across host suspend/resume in this environment.
    start_time = time.time()
    best_val = float("inf")
    best_payload = None
    # Baseline evaluation and initial best checkpoint are also full validation.
    baseline = validation_objective(model, S_val, features_val, Z_val, cfg, w)
    history["val_objective"].append(baseline)
    history["eval_iteration"].append(0)
    history["w"].append(None if w is None else float(w.detach().cpu()))
    best_val = baseline
    best_payload = payload(0, best_val)
    torch.save(best_payload, ckpt_dir / "best.pt")

    n_train = S_train.shape[0]
    for iteration in range(1, n_iters + 1):
        model.train()
        indices = torch.randint(n_train, (min(batch_size, n_train),), generator=generator)
        indices = indices.to(device)
        optimizer.zero_grad(set_to_none=True)
        pnl = _pnl(model, S_train[indices], features_train[indices], Z_train[indices],
                   0.0 if risk in ("cvar", "entropic") else cfg["p0"],
                   float(cfg.get("cost_eps", 0.0)))
        # For entropic risk, log of a minibatch mean is biased for the log of
        # the full-pool mean; validation below always evaluates the full pool.
        obj = _objective(pnl, risk, w=w, alpha=float(cfg.get("cvar_alpha", .5)),
                         lam=float(cfg.get("lam", cfg.get("lambda", 1.0))))
        if not torch.isfinite(obj):
            raise FloatingPointError(f"non-finite training objective at iteration {iteration}")
        obj.backward()
        history["w_grad"].append(
            None if w is None or w.grad is None else float(w.grad.detach().cpu())
        )
        optimizer.step()
        history["train_loss"].append(float(obj.detach().cpu()))

        if iteration % eval_every == 0 or iteration == n_iters:
            val = validation_objective(model, S_val, features_val, Z_val, cfg, w)
            history["val_objective"].append(val)
            history["eval_iteration"].append(iteration)
            history["w"].append(None if w is None else float(w.detach().cpu()))
            history["wall_time"].append(time.time() - start_time)
            current = payload(iteration, val)
            torch.save(current, ckpt_dir / "last.pt")
            if val < best_val:
                best_val = val
                best_payload = current
                torch.save(best_payload, ckpt_dir / "best.pt")

    history["total_wall_time"] = time.time() - start_time
    history["best_val_objective"] = best_val
    with (result_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(_jsonable(history), f, indent=2)
    with (result_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(_jsonable(cfg), f, indent=2)
    model.load_state_dict(best_payload["model_state_dict"])
    model.eval()
    best_w = best_payload["w"]
    return model, best_w, history
