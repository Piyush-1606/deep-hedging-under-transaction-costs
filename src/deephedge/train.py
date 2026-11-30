"""Finite-sample training for deep-hedging strategies.

Paths are sampled with replacement from a fixed pre-simulated training pool.
Validation always uses the complete, separate validation pool under eval mode
and no gradients. The CVaR threshold starts at the empirical alpha-quantile of
initial training losses (a project choice). Iteration counts are configurable
and intentionally do not reproduce the paper's iteration counts.
"""
from __future__ import annotations

import json
import hashlib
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


def position_turnover_penalties(S: torch.Tensor, delta: torch.Tensor, scale=None):
    """Dimensionless mean-square holding and trade penalties.

    ``position = mean((delta / scale)**2)`` and ``turnover =
    mean(((delta_k-delta_{k-1}) / scale)**2)`` with delta_-1=0. The fixed
    per-instrument ``scale`` only sets units; each configurable weight has
    currency-squared units so the terms can be added to MSE. No cap is applied.
    """
    if S.ndim!=3 or delta.ndim!=3 or S.shape!=(delta.shape[0],delta.shape[1]+1,delta.shape[2]):
        raise ValueError("S and delta must have aligned [N,n+1,d] and [N,n,d] shapes")
    if scale is None:
        scale=torch.ones(delta.shape[-1],device=delta.device,dtype=delta.dtype)
    scale=torch.as_tensor(scale,device=delta.device,dtype=delta.dtype)
    if scale.ndim==0:scale=scale.expand(delta.shape[-1])
    if scale.shape!=(delta.shape[-1],) or not torch.isfinite(scale).all() or bool((scale<=0).any()):
        raise ValueError("regularization_scale must be positive finite scalar or [d]")
    previous=torch.cat((torch.zeros_like(delta[:,:1]),delta[:,:-1]),dim=1)
    return {"position":(delta/scale).square().mean(),
            "turnover":((delta-previous)/scale).square().mean()}


def _regularized_objective(pnl, delta, S, risk, cfg, w=None):
    base=_objective(pnl,risk,w=w,alpha=float(cfg.get("cvar_alpha",.5)),
                    lam=float(cfg.get("lam",cfg.get("lambda",1.))))
    position_weight=float(cfg.get("position_reg",0.));turnover_weight=float(cfg.get("turnover_reg",0.))
    if position_weight<0 or turnover_weight<0:
        raise ValueError("regularization weights must be nonnegative")
    terms=position_turnover_penalties(S,delta,cfg.get("regularization_scale"))
    return base+position_weight*terms["position"]+turnover_weight*terms["turnover"],base,terms


@torch.no_grad()
def _validation_metrics(model, S, features, Z, cfg, w=None) -> dict[str, float]:
    """Evaluate raw and regularized full-pool objectives without gradients."""
    was_training = model.training
    model.eval()
    delta=model(features)
    pnl=terminal_pnl_breakdown(S,delta,Z,0.0 if cfg["risk"] in ("cvar","entropic")
               else cfg.get("p0",0.0),cfg.get("cost_eps",0.0))["pnl"]
    objective,base,terms=_regularized_objective(pnl,delta,S,cfg["risk"],cfg,w)
    model.train(was_training)
    return {"raw_objective": float(base.item()),
            "regularized_objective": float(objective.item()),
            "position_penalty": float(terms["position"].item()),
            "turnover_penalty": float(terms["turnover"].item())}


@torch.no_grad()
def validation_objective(model, S, features, Z, cfg, w=None) -> float:
    """Evaluate full-pool regularized objective without changing BN stats."""
    return _validation_metrics(model, S, features, Z, cfg, w)["regularized_objective"]


def load_checkpoint(path: str | Path, model: nn.Module, *, map_location="cpu"):
    """Load a training checkpoint into ``model`` and return its saved payload."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return payload


@torch.no_grad()
def calibrate_batchnorm(model: nn.Module, features: torch.Tensor) -> dict[str, float] | None:
    """Recompute BN running moments from the complete training feature pool.

    Training data only is used. Stale exponential averages are reset and a
    single full-pool forward writes the current network's running moments.
    The returned values summarize absolute changes from the prior moments.
    """
    layers=[m for m in model.modules() if isinstance(m,nn.BatchNorm1d)]
    if not layers: return None
    old_mode=model.training; old_momenta=[m.momentum for m in layers]
    old_means=[m.running_mean.detach().clone() for m in layers]
    old_vars=[m.running_var.detach().clone() for m in layers]
    for layer in layers:
        layer.reset_running_stats(); layer.momentum=1.0
    model.train(); model(features)
    mean_drift=torch.cat([(m.running_mean-a).abs().reshape(-1) for m,a in zip(layers,old_means)])
    var_drift=torch.cat([(m.running_var-a).abs().reshape(-1) for m,a in zip(layers,old_vars)])
    for layer,momentum in zip(layers,old_momenta): layer.momentum=momentum
    model.train(old_mode)
    return {"mean_abs_drift":float(mean_drift.mean()),"mean_abs_max_drift":float(mean_drift.max()),
            "var_abs_drift":float(var_drift.mean()),"var_abs_max_drift":float(var_drift.max())}


def _running_stat_summary(model: nn.Module) -> dict[str,float] | None:
    layers=[m for m in model.modules() if isinstance(m,nn.BatchNorm1d)]
    if not layers:return None
    var=torch.cat([m.running_var.detach().reshape(-1).cpu() for m in layers])
    mean=torch.cat([m.running_mean.detach().reshape(-1).cpu() for m in layers])
    return {"running_var_min":float(var.min()),"running_var_median":float(var.median()),
            "running_var_max":float(var.max()),"running_mean_abs_max":float(mean.abs().max())}


@torch.no_grad()
def _holding_abs_summary(model: nn.Module, features: torch.Tensor) -> list[dict[str,float]]:
    was_training=model.training; model.eval(); delta=model(features).detach().abs()
    result=[]
    for j in range(delta.shape[-1]):
        x=delta[...,j].reshape(-1)
        q=torch.quantile(x,torch.tensor([.5,.95,.99],device=x.device,dtype=x.dtype))
        result.append({"median":float(q[0]),"p95":float(q[1]),"p99":float(q[2]),"max":float(x.max())})
    model.train(was_training)
    return result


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
    if (float(cfg.get("position_reg",0.)) or float(cfg.get("turnover_reg",0.))) and risk!="mse":
        raise ValueError("position/turnover regularization is currently defined only for MSE")
    n_iters = int(cfg["n_iters"]); eval_every = int(cfg["eval_every"])
    batch_size = int(cfg.get("batch_size", 256)); lr = float(cfg.get("lr", .005))
    if n_iters <= 0 or eval_every <= 0 or batch_size < 2 or lr <= 0:
        raise ValueError("n_iters/eval_every/lr must be positive and batch_size at least two")
    if cfg.get("grad_clip_norm") is not None and float(cfg["grad_clip_norm"])<=0:
        raise ValueError("grad_clip_norm must be positive")
    if risk == "mse" and "p0" not in cfg:
        raise ValueError("MSE training requires cfg.p0")
    checkpoint_selection = str(cfg.get("checkpoint_selection", "regularized_objective"))
    if checkpoint_selection not in {"regularized_objective", "raw_validation_mse"}:
        raise ValueError("checkpoint_selection must be 'regularized_objective' or 'raw_validation_mse'")
    if checkpoint_selection == "raw_validation_mse" and risk != "mse":
        raise ValueError("raw_validation_mse checkpoint selection requires risk='mse'")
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

    calibration_drift = None
    if bool(cfg.get("calibrate_batchnorm", False)):
        calibration_drift = calibrate_batchnorm(model, features_train)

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
    scheduler = None
    scheduler_cfg = cfg.get("lr_scheduler")
    if scheduler_cfg is not None:
        if not isinstance(scheduler_cfg, dict) or scheduler_cfg.get("name") != "reduce_on_plateau":
            raise ValueError("lr_scheduler must be None or a reduce_on_plateau config")
        factor = float(scheduler_cfg.get("factor", .5))
        patience = int(scheduler_cfg.get("patience", 3))
        cooldown = int(scheduler_cfg.get("cooldown", 0))
        min_lr = float(scheduler_cfg.get("min_lr", 1e-5))
        threshold = float(scheduler_cfg.get("threshold", 1e-4))
        if not 0.0 < factor < 1.0 or patience < 0 or cooldown < 0 or min_lr < 0 or threshold < 0:
            raise ValueError("invalid reduce_on_plateau scheduler parameters")
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=factor, patience=patience,
            threshold=threshold, threshold_mode=str(scheduler_cfg.get("threshold_mode", "rel")),
            cooldown=cooldown, min_lr=min_lr, eps=float(scheduler_cfg.get("eps", 1e-8)),
        )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed if seed is not None else torch.seed())

    run_name = str(cfg.get("run_name", "run"))
    ckpt_dir = Path(cfg.get("checkpoints_dir", "checkpoints")) / run_name
    result_dir = Path(cfg.get("results_dir", "results")) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir = cfg.get("checkpoint_snapshots_dir")
    if snapshot_dir is not None:
        snapshot_dir = Path(snapshot_dir)
        snapshot_dir.mkdir(parents=True, exist_ok=True)
    history = {"torch_version": torch.__version__, "config": _jsonable(cfg),
               "train_loss": [], "train_base_objective": [], "train_position_penalty": [],
               "train_turnover_penalty": [], "val_objective": [], "eval_iteration": [],
               "val_base_objective": [], "val_position_penalty": [],
               "val_turnover_penalty": [], "checkpoint_selection_value": [],
               "w": [], "w_grad": [], "grad_norm": [], "grad_norm_after_clip": [],
               "grad_max_abs": [], "wall_time": [],
               "learning_rate": [], "learning_rate_at_eval": [],
               "batchnorm_running_stats": [], "batchnorm_calibration_drift": [],
               "val_holding_abs_quantiles": []}

    def payload(iteration, selected_val_objective, selection_value):
        return {"iteration": iteration, "best_val_objective": selected_val_objective,
                "checkpoint_selection": checkpoint_selection,
                "checkpoint_selection_value": selection_value,
                "model_state_dict": {k: v.detach().cpu().clone() for k,v in model.state_dict().items()},
                "w": None if w is None else float(w.detach().cpu()),
                "config": _jsonable(cfg), "torch_version": torch.__version__}

    # Use epoch wall time here because Windows' performance counter can jump
    # across host suspend/resume in this environment.
    start_time = time.time()
    best_val = float("inf")
    best_selection_value = float("inf")
    best_payload = None
    # Baseline evaluation and initial best checkpoint are also full validation.
    baseline_metrics = _validation_metrics(model, S_val, features_val, Z_val, cfg, w)
    baseline = baseline_metrics["regularized_objective"]
    baseline_selection = (baseline_metrics["raw_objective"] if checkpoint_selection == "raw_validation_mse"
                         else baseline)
    history["val_objective"].append(baseline)
    history["val_base_objective"].append(baseline_metrics["raw_objective"])
    history["val_position_penalty"].append(baseline_metrics["position_penalty"])
    history["val_turnover_penalty"].append(baseline_metrics["turnover_penalty"])
    history["checkpoint_selection_value"].append(baseline_selection)
    history["eval_iteration"].append(0)
    history["w"].append(None if w is None else float(w.detach().cpu()))
    history["batchnorm_running_stats"].append(_running_stat_summary(model))
    history["batchnorm_calibration_drift"].append(calibration_drift)
    history["val_holding_abs_quantiles"].append(_holding_abs_summary(model,features_val))
    if scheduler is not None:
        scheduler.step(baseline)
    history["learning_rate_at_eval"].append(float(optimizer.param_groups[0]["lr"]))
    best_val = baseline
    best_selection_value = baseline_selection
    best_payload = payload(0, best_val, best_selection_value)
    torch.save(best_payload, ckpt_dir / "best.pt")
    if snapshot_dir is not None:
        torch.save(best_payload, snapshot_dir / "iteration_000000.pt")

    n_train = S_train.shape[0]
    batch_sequence_digest = hashlib.sha256() if bool(cfg.get("record_batch_sequence_hash", False)) else None
    for iteration in range(1, n_iters + 1):
        model.train()
        indices = torch.randint(n_train, (min(batch_size, n_train),), generator=generator)
        if batch_sequence_digest is not None:
            batch_sequence_digest.update(indices.numpy().astype(np.int64, copy=False).tobytes())
        indices = indices.to(device)
        optimizer.zero_grad(set_to_none=True)
        delta=model(features_train[indices])
        pnl=terminal_pnl_breakdown(S_train[indices],delta,Z_train[indices],
                   0.0 if risk in ("cvar","entropic") else cfg["p0"],
                   float(cfg.get("cost_eps",0.0)))["pnl"]
        # For entropic risk, log of a minibatch mean is biased for the log of
        # the full-pool mean; validation below always evaluates the full pool.
        obj,base_obj,reg_terms=_regularized_objective(pnl,delta,S_train[indices],risk,cfg,w)
        if not torch.isfinite(obj):
            raise FloatingPointError(f"non-finite training objective at iteration {iteration}")
        history["learning_rate"].append(float(optimizer.param_groups[0]["lr"]))
        obj.backward()
        grad_squares=[]; grad_max=0.0
        for parameter in model.parameters():
            if parameter.grad is not None:
                grad_squares.append(parameter.grad.detach().norm(2).square())
                grad_max=max(grad_max,float(parameter.grad.detach().abs().max()))
        history["grad_norm"].append(float(torch.sqrt(torch.stack(grad_squares).sum()).detach().cpu())
                                    if grad_squares else 0.0)
        history["grad_max_abs"].append(grad_max)
        clip_norm=cfg.get("grad_clip_norm")
        if clip_norm is not None:
            clip_norm=float(clip_norm)
            if clip_norm<=0: raise ValueError("grad_clip_norm must be positive")
            torch.nn.utils.clip_grad_norm_(model.parameters(),clip_norm)
        after_squares=[p.grad.detach().norm(2).square() for p in model.parameters() if p.grad is not None]
        history["grad_norm_after_clip"].append(float(torch.sqrt(torch.stack(after_squares).sum()).detach().cpu())
                                                if after_squares else 0.0)
        history["w_grad"].append(
            None if w is None or w.grad is None else float(w.grad.detach().cpu())
        )
        optimizer.step()
        history["train_loss"].append(float(obj.detach().cpu()))
        history["train_base_objective"].append(float(base_obj.detach().cpu()))
        history["train_position_penalty"].append(float(reg_terms["position"].detach().cpu()))
        history["train_turnover_penalty"].append(float(reg_terms["turnover"].detach().cpu()))

        if iteration % eval_every == 0 or iteration == n_iters:
            calibration_drift = (calibrate_batchnorm(model,features_train)
                                 if bool(cfg.get("calibrate_batchnorm",False)) else None)
            val_metrics = _validation_metrics(model, S_val, features_val, Z_val, cfg, w)
            val = val_metrics["regularized_objective"]
            selection_value = (val_metrics["raw_objective"] if checkpoint_selection == "raw_validation_mse"
                              else val)
            if scheduler is not None:
                scheduler.step(val)
            history["val_objective"].append(val)
            history["val_base_objective"].append(val_metrics["raw_objective"])
            history["val_position_penalty"].append(val_metrics["position_penalty"])
            history["val_turnover_penalty"].append(val_metrics["turnover_penalty"])
            history["checkpoint_selection_value"].append(selection_value)
            history["eval_iteration"].append(iteration)
            history["w"].append(None if w is None else float(w.detach().cpu()))
            history["wall_time"].append(time.time() - start_time)
            history["batchnorm_running_stats"].append(_running_stat_summary(model))
            history["batchnorm_calibration_drift"].append(calibration_drift)
            history["val_holding_abs_quantiles"].append(_holding_abs_summary(model,features_val))
            history["learning_rate_at_eval"].append(float(optimizer.param_groups[0]["lr"]))
            current = payload(iteration, val, selection_value)
            torch.save(current, ckpt_dir / "last.pt")
            if snapshot_dir is not None:
                torch.save(current, snapshot_dir / f"iteration_{iteration:06d}.pt")
            if selection_value < best_selection_value:
                best_val = val
                best_selection_value = selection_value
                best_payload = current
                torch.save(best_payload, ckpt_dir / "best.pt")

    history["total_wall_time"] = time.time() - start_time
    history["best_val_objective"] = best_val
    history["best_checkpoint_selection_value"] = best_selection_value
    history["checkpoint_selection"] = checkpoint_selection
    history["selected_checkpoint_iteration"] = int(best_payload["iteration"])
    history["batch_sequence_sha256"] = None if batch_sequence_digest is None else batch_sequence_digest.hexdigest()
    with (result_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(_jsonable(history), f, indent=2)
    with (result_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(_jsonable(cfg), f, indent=2)
    model.load_state_dict(best_payload["model_state_dict"])
    model.eval()
    best_w = best_payload["w"]
    return model, best_w, history
