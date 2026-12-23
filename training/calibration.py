"""Post-training calibration for Stage-1 win temperature and per-position item EOS thresholds."""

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

    mem_batches: list[torch.Tensor] = []
    pos_batches: list[np.ndarray] = []
    true_lens_by_pos: list[list[int]] = [[] for _ in range(5)]

    for start in range(0, len(indices), batch_size):
        idx_t = torch.from_numpy(indices[start : start + batch_size]).long()
        b = val_ds.get_batch(idx_t, keys=("hero_idx", "is_radiant", "pos_idx", "item_target_ids"))
        h = b["hero_idx"].to(device)
        r = b["is_radiant"].to(device)
        p = b["pos_idx"].to(device)
        dur0 = torch.zeros((h.shape[0],), device=device, dtype=torch.float32)
        enc = model.encoder.forward_with_logits(h, r, p, dur0)
        mem_batches.append(enc["slot_memory"].detach())

        p_np = b["pos_idx"].numpy()
        pos_batches.append(p_np)
        t_items = b["item_target_ids"].numpy()
        for bi in range(t_items.shape[0]):
            for si in range(10):
                pos_i = int(p_np[bi, si])
                if 0 <= pos_i < 5:
                    true_lens_by_pos[pos_i].append(int((t_items[bi, si] >= 3).sum()))

    true_avg = [
        float(np.mean(true_lens_by_pos[p])) if true_lens_by_pos[p] else 0.0 for p in range(5)
    ]
    max_steps = max(1, int(max_item_len) - 1)

    best_err = [float("inf")] * 5
    best_prob = [float(fallback_prob)] * 5
    best_pred_avg = [0.0] * 5

    for cand in candidates:
        cand_f = float(cand)
        pred_lens: list[list[int]] = [[] for _ in range(5)]
        for mem_b, p_np in zip(mem_batches, pos_batches, strict=True):
            dec_ids, _ = model.decode_items_greedy(
                mem_b,
                max_steps=max_steps,
                bos_id=BOS_ITEM_ID,
                eos_id=EOS_ITEM_ID,
                eos_penalty=eos_penalty,
                eos_stop_prob=cand_f,
            )
            dec_np = dec_ids.cpu().numpy()
            for bi in range(dec_np.shape[0]):
                for si in range(10):
                    pos_i = int(p_np[bi, si])
                    if not (0 <= pos_i < 5):
                        continue
                    cnt = 0
                    for tok in dec_np[bi, si]:
                        ti = int(tok)
                        if ti == EOS_ITEM_ID:
                            break
                        if ti >= 3:
                            cnt += 1
                    pred_lens[pos_i].append(cnt)

        for p_i in range(5):
            if not pred_lens[p_i]:
                continue
            avg_p = float(np.mean(pred_lens[p_i]))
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
