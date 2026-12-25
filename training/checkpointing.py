"""Checkpoint I/O, compatibility validation, schedule resolution, and optimizer setup."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from training.config import ModelSpec, TrainingConfig
from training.dataset import VocabIndex
from training.model import D2OracleModel


def build_model_spec(vidx: VocabIndex, cfg: TrainingConfig) -> ModelSpec:
    return ModelSpec(
        game_version_id=vidx.gv_id,
        game_version_name=vidx.gv_name,
        num_heroes=vidx.num_heroes,
        item_vocab_size=vidx.item_vocab_size,
        max_item_len=cfg.max_item_len,
        max_hero_skills=vidx.max_hero_skills,
        num_skill_classes=vidx.num_skill_classes,
        slot_talent=vidx.slot_talent,
        slot_attr=vidx.slot_attr,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_encoder_layers=cfg.num_encoder_layers,
        stage2_num_layers=cfg.stage2_num_layers,
        num_decoder_layers=cfg.num_decoder_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        stage1_pair_dim=cfg.stage1_pair_dim,
        stage1_lane_pair_dim=cfg.stage1_lane_pair_dim,
        stage1_pair_dropout=cfg.stage1_pair_dropout,
        stage1_win_trunk_scale=cfg.stage1_win_trunk_scale,
        use_stage2_block=cfg.use_stage2_block,
        eos_logit_penalty=cfg.eos_logit_penalty,
        eos_stop_prob=cfg.eos_stop_prob,
        quantized_int8=cfg.quantize_int8,
    )


def save_checkpoint(
    path: Path,
    model: D2OracleModel,
    spec: ModelSpec,
    epoch: int,
    metrics: dict[str, float],
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    best_val_score: float | None = None,
    best_val_loss: float | None = None,
    best_stage1_score: float | None = None,
    best_epoch: int | None = None,
    phase: int | None = None,
    phase1_done: bool | None = None,
    no_improve: int | None = None,
    no_improve_s2: int | None = None,
    stage2_start_epoch: int | None = None,
    history: list[dict[str, Any]] | None = None,
    schedule_config: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "spec": spec.to_dict(),
        "epoch": int(epoch),
        "metrics": metrics,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    if best_val_score is not None:
        payload["best_val_score"] = float(best_val_score)
    if best_val_loss is not None:
        payload["best_val_loss"] = float(best_val_loss)
    if best_stage1_score is not None:
        payload["best_stage1_score"] = float(best_stage1_score)
    if best_epoch is not None:
        payload["best_epoch"] = int(best_epoch)
    if phase is not None:
        payload["phase"] = int(phase)
    if phase1_done is not None:
        payload["phase1_done"] = bool(phase1_done)
    if no_improve is not None:
        payload["no_improve"] = int(no_improve)
    if no_improve_s2 is not None:
        payload["no_improve_s2"] = int(no_improve_s2)
    if stage2_start_epoch is not None:
        payload["stage2_start_epoch"] = int(stage2_start_epoch)
    if history is not None:
        payload["history"] = history
    if schedule_config is not None:
        payload["schedule_config"] = dict(schedule_config)
    torch.save(payload, path)


def resolve_adaptive_training_schedule(num_train: int, cfg: TrainingConfig) -> TrainingConfig:
    """Scale batch size, Phase-1/2 epoch budgets, and FM L2 regularization cleanly to dataset size."""
    if num_train <= 0:
        return cfg

    bs = int(cfg.batch_size)
    if num_train < 150_000 and bs > 256:
        bs = 256
    bs = min(bs, max(1, num_train))
    steps_per_ep = max(1, (num_train + bs - 1) // bs)

    target_s2_steps = max(500, int(cfg.target_stage2_steps))
    s2_epochs = min(28, max(12, round(target_s2_steps / steps_per_ep)))

    if cfg.two_phase:
        s1_epochs = min(10, max(8, round(4500 / steps_per_ep)))
        total_epochs = s1_epochs + s2_epochs
    else:
        s1_epochs = cfg.stage1_epochs
        total_epochs = max(cfg.epochs, s2_epochs)

    # Gently strengthen BilinearFM L2 regularization below 200k matches to curb early win overfitting.
    fm_scale = min(2.0, max(1.0, (200_000.0 / float(max(20_000, num_train))) ** 0.5))
    fm_l2 = round(float(cfg.fm_l2_weight) * fm_scale, 7)

    return replace(
        cfg,
        batch_size=bs,
        epochs=total_epochs,
        stage1_epochs=s1_epochs,
        fm_l2_weight=fm_l2,
    )


def _resolve_stage1_epochs(cfg: TrainingConfig) -> int:
    if not cfg.two_phase or cfg.epochs < 2:
        return 0
    if cfg.stage1_epochs is not None:
        s1 = int(cfg.stage1_epochs)
        return max(0, min(s1, cfg.epochs))
    if cfg.epochs < 3:
        return 0
    return min(cfg.epochs - 1, max(2, round(cfg.epochs * 0.35)))


def _build_adamw_cosine(
    params_or_groups: list[torch.nn.Parameter] | list[dict[str, Any]],
    *,
    lr: float,
    weight_decay: float,
    total_steps: int,
    warmup_ratio: float,
    use_amp_cuda: bool,
) -> tuple[
    torch.optim.AdamW,
    torch.optim.lr_scheduler.LambdaLR,
    torch.amp.GradScaler,
]:
    optimizer = torch.optim.AdamW(params_or_groups, lr=lr, weight_decay=weight_decay)
    steps = max(1, int(total_steps))
    warmup_steps = int(steps * warmup_ratio)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp_cuda)
    return optimizer, scheduler, scaler


def _exclude_from_weight_decay(param: torch.nn.Parameter) -> bool:
    """Exclude 1D LayerNorm/bias vectors, scalar biases, and singleton-shaped bias/CLS tokens."""
    if param.ndim < 2 or param.numel() <= 1:
        return True
    # Relative attention biases (1, nhead, 1, 1) and cls_token (1, 1, d) have <= 1 non-unit axis.
    return param.ndim > 2 and sum(dim > 1 for dim in param.shape) <= 1


def split_weight_decay_params(
    params: Iterable[torch.nn.Parameter],
    *,
    lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Split trainable parameters into decayed 2D matrices and non-decayed 1D/norm/bias tensors."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for p in params:
        if not p.requires_grad:
            continue
        if _exclude_from_weight_decay(p):
            no_decay.append(p)
        else:
            decay.append(p)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return groups


def _build_stage1_param_groups(
    model: D2OracleModel,
    *,
    base_lr: float,
    fm_lr: float,
    weight_decay: float,
    include_stage2: bool = False,
) -> list[dict[str, Any]]:
    fm_params = [p for p in model.encoder.fm_parameters() if p.requires_grad]
    fm_ids = {id(p) for p in fm_params}
    pool = model.parameters() if include_stage2 else model.encoder.stage1_parameters()
    other_params = [p for p in pool if p.requires_grad and id(p) not in fm_ids]
    groups: list[dict[str, Any]] = []
    if fm_params:
        groups.append({"params": fm_params, "lr": fm_lr, "weight_decay": 0.0})
    groups.extend(split_weight_decay_params(other_params, lr=base_lr, weight_decay=weight_decay))
    return groups


_CHECKPOINT_COMPAT_KEYS: tuple[str, ...] = (
    "model_schema_version",
    "encoder_arch_version",
    "parquet_schema_version",
    "vocab_schema_version",
    "game_version_id",
    "num_heroes",
    "item_vocab_size",
    "max_hero_skills",
    "d_model",
    "nhead",
    "num_encoder_layers",
    "stage2_num_layers",
    "num_decoder_layers",
    "dim_feedforward",
    "max_item_len",
    "stage1_pair_dim",
    "stage1_lane_pair_dim",
    "stage1_win_trunk_scale",
    "use_stage2_block",
)


def _validate_checkpoint_spec(
    saved_spec: dict[str, Any],
    spec: ModelSpec,
    ckpt_path: Path,
) -> None:
    cur_spec = spec.to_dict()
    mismatches = [k for k in _CHECKPOINT_COMPAT_KEYS if saved_spec.get(k) != cur_spec.get(k)]
    if mismatches:
        raise ValueError(
            f"Cannot load incompatible checkpoint {ckpt_path}; mismatched fields: {mismatches}. "
            "Delete the stale checkpoint or set resume=False."
        )


def _load_resume_checkpoint(
    last_path: Path,
    model: D2OracleModel,
    spec: ModelSpec,
) -> dict[str, Any]:
    ckpt = torch.load(last_path, map_location="cpu", weights_only=True)
    _validate_checkpoint_spec(ckpt.get("spec") or {}, spec, last_path)
    try:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise ValueError(
            f"Cannot resume from checkpoint {last_path}: model weights are incompatible with current "
            f"architecture ({exc}). Delete the stale checkpoint or set resume=False."
        ) from exc
    return ckpt
