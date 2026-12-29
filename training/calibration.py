"""Post-training calibration for Stage-1 win/lane temperatures and per-position item EOS thresholds."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from training.dataset import (
    BOS_ITEM_ID,
    EOS_ITEM_ID,
    IGNORE_INDEX,
    PAD_ITEM_ID,
    DotaDraftDataset,
    TensorBatchLoader,
)
from training.model import D2OracleModel

logger = logging.getLogger("d2oracle.training")


@torch.no_grad()
def fit_win_temperature(
    model: D2OracleModel,
    val_loader: TensorBatchLoader | DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    *,
    min_samples: int = 64,
    t_min: float = 0.5,
    t_max: float = 3.0,
) -> float:
    """Calibrate scalar win_temperature on validation logits minimizing exact NLL."""
    model.eval()
    logits_all: list[torch.Tensor] = []
    targets_all: list[torch.Tensor] = []
    for raw_batch in val_loader:
        batch = {
            k: (v if v.device == device else v.to(device, non_blocking=True))
            for k, v in raw_batch.items()
        }
        s1 = model.forward_stage1(batch["hero_idx"], batch["is_radiant"], batch["pos_idx"])
        logits_all.append(s1["win_logit"].squeeze(-1).float())
        targets_all.append(batch["radiant_win"].float())

    if not logits_all:
        return float(model.encoder.win_temperature.item())
    logits = torch.cat(logits_all, dim=0)
    targets = torch.cat(targets_all, dim=0)
    if logits.numel() < min_samples or not (float(targets.min()) < 0.5 < float(targets.max())):
        return float(model.encoder.win_temperature.item())

    nll_before = float(F.binary_cross_entropy_with_logits(logits, targets).item())
    grid = torch.linspace(t_min, t_max, 251, device=logits.device, dtype=torch.float32)
    nlls = torch.stack([F.binary_cross_entropy_with_logits(logits / t, targets) for t in grid])
    best_idx = int(torch.argmin(nlls).item())
    best_t = float(grid[best_idx].item())
    lo = max(t_min, best_t - 0.05)
    hi = min(t_max, best_t + 0.05)
    fine_grid = torch.linspace(lo, hi, 101, device=logits.device, dtype=torch.float32)
    fine_nlls = torch.stack(
        [F.binary_cross_entropy_with_logits(logits / t, targets) for t in fine_grid]
    )
    fine_idx = int(torch.argmin(fine_nlls).item())
    best_t = float(fine_grid[fine_idx].item())
    nll_after = float(fine_nlls[fine_idx].item())

    if nll_after < nll_before - 1e-6:
        model.encoder.win_temperature.fill_(best_t)
        probs_before = torch.sigmoid(logits)
        probs_after = torch.sigmoid(logits / best_t)
        brier_before = float(((probs_before - targets) ** 2).mean().item())
        brier_after = float(((probs_after - targets) ** 2).mean().item())
        logger.info(
            "Calibrated Stage-1 win_temperature=%.3f | val_nll %.4f -> %.4f | val_brier %.4f -> %.4f",
            best_t,
            nll_before,
            nll_after,
            brier_before,
            brier_after,
        )
        return best_t
    return float(model.encoder.win_temperature.item())


def _lane3_log_probs_from_logits5(
    logits5: torch.Tensor, temp: torch.Tensor | float
) -> torch.Tensor:
    lp5 = F.log_softmax(logits5 / temp, dim=-1)
    return torch.stack(
        [
            torch.logaddexp(lp5[..., 0], lp5[..., 1]),
            lp5[..., 2],
            torch.logaddexp(lp5[..., 3], lp5[..., 4]),
        ],
        dim=-1,
    )


@torch.no_grad()
def fit_lane_temperature(
    model: D2OracleModel,
    val_loader: TensorBatchLoader | DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    *,
    min_samples: int = 64,
    t_min: float = 0.5,
    t_max: float = 3.0,
) -> float:
    """Calibrate scalar lane_temperature on validation logits minimizing 3-class masked lane NLL."""
    model.eval()
    logits5_all: list[torch.Tensor] = []
    targets_all: list[torch.Tensor] = []
    for raw_batch in val_loader:
        batch = {
            k: (v if v.device == device else v.to(device, non_blocking=True))
            for k, v in raw_batch.items()
        }
        s1 = model.forward_stage1(batch["hero_idx"], batch["is_radiant"], batch["pos_idx"])
        logits5_all.append(s1["lane_logits5"].float())
        targets_all.append(batch["lane_targets"].long())

    if not logits5_all:
        return float(model.encoder.lane_temperature.item())
    logits5 = torch.cat(logits5_all, dim=0)
    targets = torch.cat(targets_all, dim=0)
    valid = targets != IGNORE_INDEX
    if not bool(valid.any().item()):
        return float(model.encoder.lane_temperature.item())
    valid_logits5 = logits5[valid]
    valid_targets = targets[valid].clamp(min=0, max=2)
    if valid_targets.numel() < min_samples:
        return float(model.encoder.lane_temperature.item())

    cur_t = float(model.encoder.lane_temperature.clamp(min=0.05).item())
    nll_before = float(
        F.nll_loss(_lane3_log_probs_from_logits5(valid_logits5, cur_t), valid_targets).item()
    )
    grid = torch.linspace(t_min, t_max, 251, device=valid_logits5.device, dtype=torch.float32)
    nlls = torch.stack(
        [F.nll_loss(_lane3_log_probs_from_logits5(valid_logits5, t), valid_targets) for t in grid]
    )
    best_idx = int(torch.argmin(nlls).item())
    best_t = float(grid[best_idx].item())
    lo = max(t_min, best_t - 0.05)
    hi = min(t_max, best_t + 0.05)
    fine_grid = torch.linspace(lo, hi, 101, device=valid_logits5.device, dtype=torch.float32)
    fine_nlls = torch.stack(
        [
            F.nll_loss(_lane3_log_probs_from_logits5(valid_logits5, t), valid_targets)
            for t in fine_grid
        ]
    )
    fine_idx = int(torch.argmin(fine_nlls).item())
    best_t = float(fine_grid[fine_idx].item())
    nll_after = float(fine_nlls[fine_idx].item())

    if nll_after < nll_before - 1e-6:
        model.encoder.lane_temperature.fill_(best_t)
        target_oh = F.one_hot(valid_targets, num_classes=3).to(torch.float32)
        probs_before = _lane3_log_probs_from_logits5(valid_logits5, cur_t).exp()
        probs_after = _lane3_log_probs_from_logits5(valid_logits5, best_t).exp()
        brier_before = float(((probs_before - target_oh) ** 2).sum(dim=-1).mean().item())
        brier_after = float(((probs_after - target_oh) ** 2).sum(dim=-1).mean().item())
        logger.info(
            "Calibrated Stage-1 lane_temperature=%.3f | val_lane_nll %.4f -> %.4f | val_lane_brier %.4f -> %.4f",
            best_t,
            nll_before,
            nll_after,
            brier_before,
            brier_after,
        )
        return best_t
    return float(model.encoder.lane_temperature.item())


@torch.no_grad()
def _trace_greedy_item_eos(
    model: D2OracleModel,
    slot_memory: torch.Tensor,
    *,
    max_steps: int,
    bos_id: int = BOS_ITEM_ID,
    eos_id: int = EOS_ITEM_ID,
    eos_penalty: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run one greedy pass with <EOS> blocked (thresh=1.01) to trace exact per-step stop state."""
    bsz, _, d = slot_memory.shape
    device = slot_memory.device
    n_streams = bsz * 10
    vocab_size = model.spec.item_vocab_size

    expanded_memory = slot_memory.unsqueeze(1).expand(bsz, 10, 10, d).reshape(n_streams, 10, d)
    target_slots = (
        torch.arange(10, device=device, dtype=torch.long)
        .unsqueeze(0)
        .expand(bsz, 10)
        .reshape(n_streams)
    )

    seq = torch.full((n_streams, 1), bos_id, dtype=torch.long, device=device)
    bought_mask = torch.zeros((n_streams, vocab_size), dtype=torch.bool, device=device)
    bought_mask[:, 0] = True
    bought_mask[:, bos_id] = True
    finished = torch.zeros((n_streams,), dtype=torch.bool, device=device)

    p_eos_arr = np.ones((n_streams, max_steps), dtype=np.float32)
    eos_top1_arr = np.ones((n_streams, max_steps), dtype=bool)
    has_item_arr = np.zeros((n_streams, max_steps), dtype=bool)
    is_item_arr = np.zeros((n_streams, max_steps), dtype=bool)

    eff_eos_penalty = float(eos_penalty)
    eos_block_thresh = torch.full((n_streams,), 1.01, device=device, dtype=torch.float32)

    for step_idx in range(max_steps):
        logits, _ = model.item_decoder(expanded_memory, target_slots, seq)
        step_logits = logits[:, -1, :].masked_fill(bought_mask, -1e9)
        probs = F.softmax(step_logits, dim=-1)
        p_eos = probs[:, eos_id]
        has_item = (step_logits[:, 3:] > -1e8).any(dim=-1)

        if eff_eos_penalty != 0.0:
            pen_logits = step_logits.clone()
            pen_logits[:, eos_id] = pen_logits[:, eos_id] - eff_eos_penalty
            eos_top1 = torch.argmax(pen_logits, dim=-1) == eos_id
        else:
            eos_top1 = torch.argmax(step_logits, dim=-1) == eos_id

        p_eos_arr[:, step_idx] = p_eos.cpu().numpy()
        eos_top1_arr[:, step_idx] = (finished | eos_top1).cpu().numpy()
        has_item_arr[:, step_idx] = ((~finished) & has_item).cpu().numpy()

        block_eos = has_item & (p_eos < eos_block_thresh)
        blocked_logits = step_logits.clone()
        blocked_logits[:, eos_id] = torch.where(
            block_eos,
            torch.full_like(blocked_logits[:, eos_id], -1e9),
            blocked_logits[:, eos_id],
        )
        if eff_eos_penalty != 0.0:
            blocked_logits[:, eos_id] = blocked_logits[:, eos_id] - eff_eos_penalty

        cand_tok = torch.argmax(blocked_logits, dim=-1)
        next_tok = torch.where(finished, torch.full_like(cand_tok, eos_id), cand_tok)
        finished = finished | (next_tok == eos_id)

        is_item = next_tok >= 3
        is_item_arr[:, step_idx] = is_item.cpu().numpy()

        safe_idx = torch.where(is_item, next_tok, torch.full_like(next_tok, eos_id))
        bought_mask.scatter_(1, safe_idx.unsqueeze(1), is_item.unsqueeze(1))
        seq = torch.cat([seq, next_tok.unsqueeze(1)], dim=1)
        if bool(finished.all()):
            break

    return (
        p_eos_arr.reshape(bsz, 10, max_steps),
        eos_top1_arr.reshape(bsz, 10, max_steps),
        has_item_arr.reshape(bsz, 10, max_steps),
        is_item_arr.reshape(bsz, 10, max_steps),
    )


@torch.no_grad()
def tune_eos_stop_prob_by_pos(
    model: D2OracleModel,
    val_ds: DotaDraftDataset,
    device: torch.device,
    *,
    max_item_len: int,
    eos_penalty: float = 0.0,
    fallback_prob: float = 0.22,
    max_matches: int = 1024,
    batch_size: int = 128,
    candidates: Sequence[float] = (
        0.0,
        0.04,
        0.06,
        0.08,
        0.10,
        0.12,
        0.14,
        0.16,
        0.18,
        0.20,
        0.22,
        0.26,
        0.30,
        0.34,
        0.38,
        0.44,
        0.52,
        0.62,
    ),
) -> tuple[list[float], float]:
    """Tune per-position eos_stop_prob [P1..P5] on val_ds to match true avg item lengths."""
    n_val = len(val_ds)
    if n_val == 0:
        default_vec = [round(float(fallback_prob), 3)] * 5
        return default_vec, round(float(fallback_prob), 3)

    model.eval()
    n_eval = min(n_val, int(max_matches))
    if n_val > n_eval:
        indices = np.linspace(0, n_val - 1, n_eval, dtype=np.int64)
    else:
        indices = np.arange(n_val, dtype=np.int64)

    max_steps = max(1, int(max_item_len) - 1)
    pos_valid_l: list[np.ndarray] = []
    true_len_valid_l: list[np.ndarray] = []
    p_eos_valid_l: list[np.ndarray] = []
    eos_top1_valid_l: list[np.ndarray] = []
    has_item_valid_l: list[np.ndarray] = []
    is_item_valid_l: list[np.ndarray] = []

    for start in range(0, len(indices), batch_size):
        idx_t = torch.from_numpy(indices[start : start + batch_size]).long()
        b = val_ds.get_batch(idx_t, keys=("hero_idx", "is_radiant", "pos_idx", "item_target_ids"))
        p_np = b["pos_idx"].numpy()
        t_items = b["item_target_ids"].numpy()
        valid_mask = (t_items[:, :, 0] != PAD_ITEM_ID) & (p_np >= 0) & (p_np < 5)
        if not bool(valid_mask.any()):
            continue

        h = b["hero_idx"].to(device)
        r = b["is_radiant"].to(device)
        p = b["pos_idx"].to(device)
        dur0 = torch.zeros((h.shape[0],), device=device, dtype=torch.float32)
        enc = model.encoder.forward_with_logits(h, r, p, dur0)
        mem_b = enc["slot_memory"].detach()

        p_eos_b, eos_top1_b, has_item_b, is_item_b = _trace_greedy_item_eos(
            model,
            mem_b,
            max_steps=max_steps,
            bos_id=BOS_ITEM_ID,
            eos_id=EOS_ITEM_ID,
            eos_penalty=eos_penalty,
        )

        pos_valid_l.append(p_np[valid_mask])
        true_len_valid_l.append((t_items[valid_mask] >= 3).sum(axis=-1))
        p_eos_valid_l.append(p_eos_b[valid_mask])
        eos_top1_valid_l.append(eos_top1_b[valid_mask])
        has_item_valid_l.append(has_item_b[valid_mask])
        is_item_valid_l.append(is_item_b[valid_mask])

    if not pos_valid_l:
        default_vec = [round(float(fallback_prob), 3)] * 5
        return default_vec, round(float(fallback_prob), 3)

    pos_all = np.concatenate(pos_valid_l, axis=0)
    true_len_all = np.concatenate(true_len_valid_l, axis=0)
    p_eos_all = np.concatenate(p_eos_valid_l, axis=0)
    eos_top1_all = np.concatenate(eos_top1_valid_l, axis=0)
    has_item_all = np.concatenate(has_item_valid_l, axis=0)
    is_item_all = np.concatenate(is_item_valid_l, axis=0)

    n_valid = int(pos_all.shape[0])
    cum_items = np.zeros((n_valid, max_steps + 1), dtype=np.int32)
    cum_items[:, 1:] = np.cumsum(is_item_all, axis=1)
    row_arange = np.arange(n_valid, dtype=np.int64)

    pos_masks = [pos_all == p_i for p_i in range(5)]
    true_avg = [
        float(true_len_all[pos_masks[p_i]].mean()) if bool(pos_masks[p_i].any()) else 0.0
        for p_i in range(5)
    ]

    best_err = [float("inf")] * 5
    best_prob = [float(fallback_prob)] * 5
    best_pred_avg = [0.0] * 5

    for cand in candidates:
        cand_f = float(cand)
        if cand_f > 0.0:
            block_eos = has_item_all & (p_eos_all < np.float32(cand_f))
            stops = (~block_eos) & eos_top1_all
        else:
            stops = eos_top1_all
        any_stop = stops.any(axis=1)
        first_stop = np.argmax(stops, axis=1)
        pred_len = np.where(any_stop, cum_items[row_arange, first_stop], cum_items[:, max_steps])

        for p_i in range(5):
            pm = pos_masks[p_i]
            if not bool(pm.any()):
                continue
            avg_p = float(pred_len[pm].mean())
            err = abs(avg_p - true_avg[p_i]) + 1e-4 * abs(cand_f - float(fallback_prob))
            if err < best_err[p_i]:
                best_err[p_i] = err
                best_prob[p_i] = cand_f
                best_pred_avg[p_i] = avg_p

    tuned_vec = [round(x, 3) for x in best_prob]
    tuned_scalar = round(float(np.mean(tuned_vec)), 3)
    logger.info(
        "Tuned per-position eos_stop_prob_by_pos=%s (scalar=%.3f) | pred_len=%s vs true_len=%s",
        tuned_vec,
        tuned_scalar,
        [round(x, 2) for x in best_pred_avg],
        [round(x, 2) for x in true_avg],
    )
    return tuned_vec, tuned_scalar
