"""Training and ONNX parity tests."""

from __future__ import annotations

import copy
import json
import sys
import types
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from collector.validator import validate_and_transform_match
from shared.constants import (
    ATTRIBUTE_BONUS_ABILITY_ID,
    MISSING_STAT_SENTINEL,
    PARQUET_ARROW_SCHEMA,
)
from tests.conftest import make_raw_stratz_match
from training.calibration import fit_lane_temperature, tune_eos_stop_prob_by_pos
from training.checkpointing import _build_stage1_param_groups, split_weight_decay_params
from training.config import (
    ENCODER_ARCH_VERSION,
    MODEL_SCHEMA_VERSION,
    ModelSpec,
    TrainingConfig,
)
from training.dataset import (
    BOS_ITEM_ID,
    EOS_ITEM_ID,
    IGNORE_INDEX,
    PAD_ITEM_ID,
    STAGE1_BATCH_KEYS,
    DotaDraftDataset,
    TensorBatchLoader,
    VocabIndex,
    build_streaming_datasets,
    compute_recency_weights,
    download_hf_dataset,
    infer_zero_talent_tiers,
    load_parquet_rows,
    split_rows_train_val,
)
from training.diagnostics import (
    _skill_legality_stats,
    build_model_summary_metadata,
    collect_validation_diagnostics,
    format_sample_comparison,
    package_export_bundle,
    plot_training_curves,
    write_training_report,
)
from training.export_onnx import export_to_onnx
from training.losses import (
    build_masked_item_target_distribution,
    compute_batch_metrics,
    compute_multitask_loss,
    compute_multitask_loss_tensors,
)
from training.model import (
    CausalSkillHead,
    D2OracleEncoder,
    D2OracleModel,
    _derive_skill_rank_caps_from_mask,
)
from training.train import (
    _binary_roc_auc,
    _compute_val_selection_score,
    _optimizer_step,
    _run_epoch,
    build_model_spec,
    compute_stage1_val_score,
    compute_stage2_val_score,
    fit_win_temperature,
    mirror_batch_radiant_dire,
    resolve_adaptive_training_schedule,
    train_from_datasets,
    train_from_rows,
    train_from_shards,
)
from training.verify_onnx import verify_onnx_parity


def _make_training_row(
    *,
    match_id: int,
    start_datetime: int,
    radiant_win: bool = True,
    duration_seconds: int = 2100,
    is_pro: bool = False,
    top_lane_outcome: str | None = "RADIANT_VICTORY",
    mid_lane_outcome: str | None = "TIE",
    bottom_lane_outcome: str | None = "DIRE_STOMP",
    gold_lead_10m: int | None = 1400,
    xp_lead_10m: int | None = -600,
    dmg_taken_override: list[int] | None = None,
    healing_override: list[int] | None = None,
) -> dict[str, Any]:
    """Create a synthetic v2 Parquet-compatible row valid for sample_vocab."""
    hero_ids = [1, 155, 1, 155, 1, 155, 1, 155, 1, 155]
    dmg_taken = (
        dmg_taken_override
        if dmg_taken_override is not None
        else [18000, 14000, 26000, 12000, 10000, 19000, 15000, 24000, 13000, 11000]
    )
    healing = (
        healing_override
        if healing_override is not None
        else [0, 3200, 400, 1800, 4200, 0, 100, 50, 100, 50]
    )
    return {
        "match_id": match_id,
        "start_datetime": start_datetime,
        "duration_seconds": duration_seconds,
        "radiant_win": radiant_win,
        "game_version_id": 190,
        "game_version_name": "7.41f",
        "game_mode": "CAPTAINS_MODE" if is_pro else "ALL_PICK_RANKED",
        "lobby_type": "RANKED",
        "bracket": 8,
        "rank": 80,
        "average_rank": 80,
        "actual_rank": 80,
        "league_id": 19222 if is_pro else 0,
        "is_pro": is_pro,
        "source": "stratz_pro" if is_pro else "opendota_public",
        "top_lane_outcome": top_lane_outcome,
        "mid_lane_outcome": mid_lane_outcome,
        "bottom_lane_outcome": bottom_lane_outcome,
        "radiant_gold_lead_10m": gold_lead_10m,
        "radiant_xp_lead_10m": xp_lead_10m,
        "player_slots": [0, 1, 2, 3, 4, 128, 129, 130, 131, 132],
        "is_radiant": [True] * 5 + [False] * 5,
        "hero_ids": hero_ids,
        "positions": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5],
        "variant": [1] * 10,
        "kills": [8, 9, 5, 3, 2, 6, 7, 4, 2, 1],
        "deaths": [3, 4, 6, 7, 8, 5, 5, 7, 8, 9],
        "assists": [9, 10, 14, 18, 19, 8, 9, 11, 15, 17],
        "last_hits": [310, 260, 195, 75, 45, 290, 240, 180, 65, 35],
        "denies": [18, 15, 11, 3, 2, 16, 12, 9, 2, 1],
        "gpm": [680, 610, 490, 340, 290, 640, 580, 460, 310, 270],
        "xpm": [760, 740, 580, 420, 360, 720, 700, 540, 390, 330],
        "networth": [23000, 20500, 16500, 11000, 9200, 21500, 19200, 15200, 10200, 8600],
        "levels": [24, 24, 21, 18, 17, 23, 23, 20, 17, 16],
        "hero_damage": [26000, 29000, 19000, 12000, 9000, 24000, 25000, 17000, 11000, 8000],
        "tower_damage": [7500, 3200, 2100, 400, 200, 4100, 2000, 1500, 300, 100],
        "hero_healing": healing,
        "hero_damage_received": dmg_taken,
        "final_items": [[63, 1, 116, 204, 0, 0] for _ in range(10)],
        "purchase_item_ids": [[63, 1, 116, 204] for _ in range(10)],
        "purchase_times": [[420, 780, 1200, 1600] for _ in range(10)],
        "key_item_ids": [[63, 1, 116, 204] for _ in range(10)],
        "key_item_times": [[420, 780, 1200, 1600] for _ in range(10)],
        "ability_learn_ids": [
            [
                5003,
                5004,
                7314,
                5003,
                5004,
                5006,
                1495,
                6800,
                6606,
                6012,
                0,
                ATTRIBUTE_BONUS_ABILITY_ID,
            ]
            if hid == 1
            else [1659, 1660, 1661, 1659, 1660, 1662, 8001]
            for hid in hero_ids
        ],
        "ability_learn_times": [
            list(range(60, 12 * 60 + 1, 60)) if hid == 1 else list(range(60, 7 * 60 + 1, 60))
            for hid in hero_ids
        ],
        "ability_learn_levels": [
            [1, 2, 3, 4, 5, 6, 10, 15, 20, 25, 16, 18] if hid == 1 else [1, 2, 3, 4, 5, 6, 10]
            for hid in hero_ids
        ],
        "ability_learn_ranks": [[1] * 12 if hid == 1 else [1] * 7 for hid in hero_ids],
        "ability_learn_is_talent": [
            [False, False, False, False, False, False, True, True, True, True, False, False]
            if hid == 1
            else [False, False, False, False, False, False, True]
            for hid in hero_ids
        ],
    }


def test_vocab_index_masks_and_duplicate_talent_names(sample_vocab: dict[str, Any]) -> None:
    vocab = copy.deepcopy(sample_vocab)
    vocab["heroes"]["by_id"]["1"]["skill_ability_ids"] = [5003, 5004, 7314]
    vocab["heroes"]["by_id"]["1"]["talent_tiers"]["15"] = [6800, 999901, 665]
    vocab["abilities"]["by_id"]["999901"] = {
        "id": 999901,
        "name": "special_bonus_dup_test",
        "is_talent": True,
        "display_name": "+10 Test",
    }
    vocab["abilities"]["by_id"]["6800"] = {
        "id": 6800,
        "name": "special_bonus_dup_test",
        "is_talent": True,
        "display_name": "+10 Test",
    }

    vidx = VocabIndex(vocab)
    mask = vidx.build_skill_mask()
    assert mask.shape == (vidx.num_heroes + 1, 18, vidx.num_skill_classes)

    am_idx = vidx.hero_id_to_idx[1]
    assert torch.all(mask[am_idx, :, :3])
    assert not torch.any(mask[am_idx, :, 3])
    # Talents are decoded via talent_targets rather than consuming 1..18 skill slots
    assert not torch.any(mask[am_idx, :, vidx.slot_talent])
    # Attribute Bonus unlocks at hero level 6 (indices 5..17), matching web decoder
    assert not torch.any(mask[am_idx, :5, vidx.slot_attr])
    assert torch.all(mask[am_idx, 5:, vidx.slot_attr])

    choices = {vidx.hero_talent_id_to_choice[1][tid] for tid in (6800, 999901, 665)}
    assert choices == {(1, 0), (1, 1)}

    tok_204 = vidx.map_item_id(204)
    assert tok_204 is not None and tok_204 >= 3
    assert tok_204 == vidx.map_item_id(104)
    assert vidx.map_item_id(999999) is None


def test_schema_version_rejection_and_leak_free_split(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    vidx = VocabIndex(sample_vocab)
    cfg = TrainingConfig(d_model=32, nhead=4)
    spec = build_model_spec(vidx, cfg)
    assert spec.model_schema_version == MODEL_SCHEMA_VERSION

    bad_spec = spec.to_dict()
    bad_spec["model_schema_version"] = 1
    with pytest.raises(ValueError, match="model_schema_version"):
        ModelSpec.from_dict(bad_spec)

    bad_vocab = copy.deepcopy(sample_vocab)
    bad_vocab["schema_version"] = 999
    with pytest.raises(ValueError, match="vocab schema_version"):
        VocabIndex(bad_vocab)

    # Reject legacy Parquet missing v2 columns
    old_shard = tmp_path / "legacy_v1.parquet"
    pq.write_table(pa.Table.from_pylist([{"match_id": 1}]), old_shard)
    with pytest.raises(ValueError, match="missing columns"):
        load_parquet_rows([old_shard])

    # Deduplicate duplicate match_id across shards and enforce zero leakage
    row1 = _make_training_row(match_id=101, start_datetime=1000)
    row1_dup = _make_training_row(match_id=101, start_datetime=1000)
    row2 = _make_training_row(match_id=102, start_datetime=2000)
    row3 = _make_training_row(match_id=103, start_datetime=3000)
    train_rows, val_rows = split_rows_train_val([row1, row1_dup, row2, row3], val_split=0.33)
    assert len(train_rows) == 2
    assert len(val_rows) == 1
    assert val_rows[0]["match_id"] == 103
    assert {r["match_id"] for r in train_rows}.isdisjoint({r["match_id"] for r in val_rows})


def test_dataset_encoding_and_stage2_target_masks(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    vidx = VocabIndex(sample_vocab)

    raw1 = make_raw_stratz_match(match_id=101, start_datetime=1794580000, did_radiant_win=True)
    raw2 = make_raw_stratz_match(match_id=102, start_datetime=1794590000, did_radiant_win=False)
    rec1 = validate_and_transform_match(
        raw1, active_gv_id=190, active_gv_name="7.41f", source="opendota_public", vocab=sample_vocab
    ).record
    rec2 = validate_and_transform_match(
        raw2, active_gv_id=190, active_gv_name="7.41f", source="opendota_public", vocab=sample_vocab
    ).record
    assert rec1 is not None and rec2 is not None

    shard_path = tmp_path / "shard.parquet"
    pq.write_table(pa.Table.from_pylist([rec1, rec2], schema=PARQUET_ARROW_SCHEMA), shard_path)
    rows = load_parquet_rows([shard_path])
    train_rows, val_rows = split_rows_train_val(rows, val_split=0.5, seed=42)
    assert len(train_rows) == 1 and len(val_rows) == 1
    assert val_rows[0]["match_id"] == 102

    # Build row with:
    # - slot 2 hero_damage_received = -1 (Radiant damaged_taken share masked, Dire share still valid)
    # - Radiant heal sum = 9600 >= 500 (share valid), Dire heal sum = 300 < 500 (share masked, HPM still valid)
    # - gold lead None -> masked; xp lead present -> unmasked
    rich_row = _make_training_row(
        match_id=200,
        start_datetime=1794600000,
        duration_seconds=2100,  # 35.0 min
        top_lane_outcome="RADIANT_STOMP",
        mid_lane_outcome="TIE",
        bottom_lane_outcome=None,
        gold_lead_10m=None,
        xp_lead_10m=-850,
        dmg_taken_override=[
            18000,
            14000,
            MISSING_STAT_SENTINEL,
            12000,
            10000,
            19000,
            15000,
            24000,
            13000,
            11000,
        ],
        healing_override=[0, 3200, 400, 1800, 4200, 0, 100, 50, 100, 50],
    )
    ds = DotaDraftDataset([rich_row], vidx, max_item_len=8)
    sample = ds[0]

    assert "is_pro" not in sample
    assert sample["hero_idx"].shape == (10,)
    assert sample["item_input_ids"][0, 0].item() == BOS_ITEM_ID
    assert sample["item_target_ids"][0, 4].item() == EOS_ITEM_ID
    assert torch.all(sample["item_target_ids"][0, 5:] == PAD_ITEM_ID)
    assert torch.all(sample["item_time_mask"][0, :4] == 1.0)
    assert torch.all(sample["item_time_mask"][0, 4:] == 0.0)
    assert pytest.approx(sample["item_target_minutes"][0, 0].item(), rel=1e-4) == 7.0

    # Lane & @10m targets
    assert sample["lane_targets"].tolist() == [0, 1, IGNORE_INDEX]
    assert sample["lead10_mask"].tolist() == [0.0, 1.0]
    assert pytest.approx(sample["lead10_targets"][1].item(), rel=1e-4) == -850.0

    # Combat DPM / HPM & team shares
    # Slot 2 had hero_damage_received == -1 -> rate masked (0.0) & Radiant damage_taken share masked
    assert sample["combat_rate_mask"][2, 2].item() == 0.0
    assert sample["combat_rate_mask"][0, 2].item() == 1.0
    assert sample["combat_share_mask"][0, 2].item() == 0.0
    assert sample["combat_share_mask"][1, 2].item() == 1.0
    # Dire heal sum = 300 < 500 -> Dire healing share masked, Radiant valid, Dire HPM still unmasked
    assert sample["combat_share_mask"][0, 3].item() == 1.0
    assert sample["combat_share_mask"][1, 3].item() == 0.0
    assert torch.all(sample["combat_rate_mask"][:, 3] == 1.0)
    assert pytest.approx(sample["combat_shares"][0, :, 0].sum().item(), abs=1e-5) == 1.0

    # Econ/KDA rates at 35 min (3.5 x 10m): slot 0 kills=8 -> 8/3.5, last_hits=310 -> 310/35
    assert pytest.approx(sample["econ_kda_targets"][0, 0].item(), rel=1e-4) == 680.0
    assert pytest.approx(sample["econ_kda_targets"][0, 2].item(), rel=1e-4) == 310.0 / 35.0
    assert pytest.approx(sample["econ_kda_targets"][0, 3].item(), rel=1e-4) == 8.0 / 3.5

    # Skills & talents: decoupled talents populate talent_targets without overwriting skill_targets; lvl 17 is valid.
    assert sample["skill_targets"][0, 9].item() == IGNORE_INDEX
    assert sample["skill_targets"][0, 15].item() == IGNORE_INDEX
    assert sample["skill_targets"][0, 16].item() == IGNORE_INDEX
    assert sample["skill_targets"][0, 17].item() == vidx.slot_attr
    assert sample["talent_targets"][0].tolist() == [0, 0, 0, 0]


def test_encoder_twostage_invariants_and_gradient_isolation(
    sample_vocab: dict[str, Any],
) -> None:
    vidx = VocabIndex(sample_vocab)
    cfg = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
    )
    spec = build_model_spec(vidx, cfg)
    enc = D2OracleEncoder(spec, vidx.build_skill_mask())
    enc.eval()
    assert not hasattr(enc, "pro_emb")

    hero_idx = torch.tensor([[vidx.hero_id_to_idx[1]] * 5 + [vidx.hero_id_to_idx[155]] * 5])
    is_rad = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]])
    pos_idx = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]])

    out_auto = enc(hero_idx, is_rad, pos_idx, torch.tensor([0.0]))
    out_long = enc(hero_idx, is_rad, pos_idx, torch.tensor([50.0]))
    (
        win_prob,
        dur_q,
        lane_probs,
        lead10,
        combat_rates,
        combat_shares,
        econ_q,
        skill_logits,
        talent_logits,
        slot_mem,
    ) = out_auto

    assert win_prob.shape == (1, 1) and 0.0 <= win_prob.item() <= 1.0
    assert (
        dur_q.shape == (1, 3) and dur_q[0, 0] >= 15.0 and dur_q[0, 0] <= dur_q[0, 1] <= dur_q[0, 2]
    )
    assert lane_probs.shape == (1, 3, 3) and torch.allclose(
        lane_probs.sum(dim=-1), torch.ones(1, 3), atol=1e-5
    )
    assert lead10.shape == (1, 2)
    assert combat_rates.shape == (1, 10, 4) and torch.all(combat_rates >= 0.0)
    assert combat_shares.shape == (1, 2, 5, 4) and torch.allclose(
        combat_shares.sum(dim=2), torch.ones(1, 2, 4), atol=1e-5
    )
    assert econ_q.shape == (1, 10, 6, 3) and torch.all(econ_q >= 0.0)
    assert torch.all(econ_q[..., 0] <= econ_q[..., 1]) and torch.all(
        econ_q[..., 1] <= econ_q[..., 2]
    )
    assert talent_logits.shape == (1, 10, 4, 2)
    assert slot_mem.shape == (1, 10, 32)
    assert torch.all(skill_logits[0, :, :9, vidx.slot_talent] < -5000.0)

    # duration_override=50.0 must preserve Stage-1 outputs identically while modifying Stage-2 slot_memory
    for idx_s1 in range(4):
        assert torch.allclose(out_auto[idx_s1], out_long[idx_s1], atol=1e-6)
    assert float(torch.max(torch.abs(out_auto[-1] - out_long[-1])).item()) > 1e-5

    # Stage-2 backward pass must never propagate gradients into Stage-1 heads (detached scenario)
    enc.train()
    enc.zero_grad(set_to_none=True)
    full = enc.forward_with_logits(hero_idx, is_rad, pos_idx)
    stage2_only_loss = (
        full["combat_rates"].sum()
        + full["econ_kda_quantiles"].sum()
        + full["combat_share_logits"].sum()
        + full["skill_logits"].sum()
        + full["talent_logits"].sum()
    )
    stage2_only_loss.backward()
    for p in enc.stage1_parameters():
        assert p.grad is None or torch.all(p.grad == 0)


def test_multitask_loss_all_masked_targets_no_nan(sample_vocab: dict[str, Any]) -> None:
    vidx = VocabIndex(sample_vocab)
    cfg = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=6,
    )
    spec = build_model_spec(vidx, cfg)
    model = D2OracleModel(spec, vidx.build_skill_mask())

    bsz, T = 2, 6
    batch = {
        "hero_idx": torch.ones((bsz, 10), dtype=torch.long),
        "is_radiant": torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]] * bsz, dtype=torch.long),
        "pos_idx": torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]] * bsz, dtype=torch.long),
        "radiant_win": torch.tensor([1.0, 0.0], dtype=torch.float32),
        "duration_min": torch.tensor([35.0, 42.0], dtype=torch.float32),
        "lane_targets": torch.full((bsz, 3), IGNORE_INDEX, dtype=torch.long),
        "lead10_targets": torch.zeros((bsz, 2), dtype=torch.float32),
        "lead10_mask": torch.zeros((bsz, 2), dtype=torch.float32),
        "combat_rates": torch.zeros((bsz, 10, 4), dtype=torch.float32),
        "combat_rate_mask": torch.zeros((bsz, 10, 4), dtype=torch.float32),
        "combat_shares": torch.full((bsz, 2, 5, 4), 0.2, dtype=torch.float32),
        "combat_share_mask": torch.zeros((bsz, 2, 4), dtype=torch.float32),
        "econ_kda_targets": torch.zeros((bsz, 10, 6), dtype=torch.float32),
        "econ_kda_mask": torch.zeros((bsz, 10, 6), dtype=torch.float32),
        "item_input_ids": torch.full((bsz, 10, T), BOS_ITEM_ID, dtype=torch.long),
        "item_target_ids": torch.full((bsz, 10, T), PAD_ITEM_ID, dtype=torch.long),
        "item_target_minutes": torch.zeros((bsz, 10, T), dtype=torch.float32),
        "item_time_mask": torch.zeros((bsz, 10, T), dtype=torch.float32),
        "skill_targets": torch.full((bsz, 10, 18), IGNORE_INDEX, dtype=torch.long),
        "talent_targets": torch.full((bsz, 10, 4), IGNORE_INDEX, dtype=torch.long),
        "sample_weight": torch.ones((bsz,), dtype=torch.float32),
    }
    outputs = model(
        batch["hero_idx"],
        batch["is_radiant"],
        batch["pos_idx"],
        batch["item_input_ids"],
    )
    loss, scalars = compute_multitask_loss(outputs, batch, cfg)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(torch.tensor(v)) for v in scalars.values())
    loss.backward()


def test_end_to_end_train_export_and_onnx_parity(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    rows = [
        _make_training_row(
            match_id=1000 + i,
            start_datetime=1794580000 + i * 600,
            radiant_win=(i % 2 == 0),
            duration_seconds=1800 + i * 90,
            is_pro=(i % 3 == 0),
        )
        for i in range(12)
    ]
    ckpt_dir = tmp_path / "ckpt"
    export_dir = tmp_path / "exports"
    cfg = TrainingConfig(
        checkpoint_dir=ckpt_dir,
        export_dir=export_dir,
        d_model=32,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_item_len=8,
        batch_size=4,
        epochs=2,
        lr=1e-3,
        use_amp=False,
    )
    train_res = train_from_rows(rows[:10], rows[10:], sample_vocab, cfg)
    assert train_res["best_checkpoint"].exists()
    assert train_res["vocab_path"].exists()
    assert train_res["model_config_path"].exists()

    exported = export_to_onnx(train_res["best_checkpoint"], export_dir)
    assert exported["encoder"].exists()
    assert exported["decoder"].exists()
    assert exported["model_config"].exists()
    assert exported["vocab"].exists()

    parity = verify_onnx_parity(train_res["best_checkpoint"], export_dir, atol=1e-4)
    assert parity["passed"] is True
    for name, diff in parity["max_diffs"].items():
        assert diff < 1e-4, f"{name} exceeded tolerance: {diff}"


def test_real_patch_vocab_export_parity_and_payload_budget_if_present(tmp_path: Path) -> None:
    vocab_file = next(
        (
            p
            for p in (Path("web/public/models/vocab.json"), Path("data/constants/vocab_190.json"))
            if p.exists()
        ),
        None,
    )
    if vocab_file is None:
        pytest.skip("No real patch vocab.json present locally")

    vocab = json.loads(vocab_file.read_text(encoding="utf-8"))
    vidx = VocabIndex(vocab)
    cfg = TrainingConfig(
        d_model=192,
        nhead=6,
        num_encoder_layers=2,
        stage2_num_layers=3,
        num_decoder_layers=3,
        dim_feedforward=512,
        dropout=0.0,
        max_item_len=12,
    )
    spec = build_model_spec(vidx, cfg)
    model = D2OracleModel(spec, vidx.build_skill_mask())
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best.pt"
    (ckpt_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    torch.save(
        {"epoch": 1, "spec": spec.to_dict(), "model_state_dict": model.state_dict()}, ckpt_path
    )

    export_dir = tmp_path / "exports"
    exported = export_to_onnx(ckpt_path, export_dir)
    parity = verify_onnx_parity(ckpt_path, export_dir, atol=1e-4)
    assert parity["passed"] is True

    total_bytes = sum(p.stat().st_size for p in exported.values())
    total_mb = total_bytes / (1024 * 1024)
    # Keep browser model payload within the 25 MB budget
    assert total_mb <= 25.0, f"Browser bundle size {total_mb:.2f} MB exceeded 25 MB budget"


def test_v2_vocab_aliases_preult_mask_and_ptensor_dataset(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    vocab = copy.deepcopy(sample_vocab)
    # Add a paired non-levelable alias slot (9992 -> 5003) inside hero 1 skill list, plus Meepo (82)
    am = vocab["heroes"]["by_id"]["1"]
    am["skill_ability_ids"] = [5003, 9992, 5004, 7314, 5006]
    vocab["abilities"]["by_id"]["9992"] = {
        "id": 9992,
        "name": "antimage_paired_alias",
        "display_name": "Paired Alias",
        "is_talent": False,
        "is_innate": False,
        "is_levelable": False,
        "is_ultimate": False,
        "img": None,
    }
    vocab["abilities"]["by_id"]["5006"]["is_ultimate"] = True
    vocab["abilities"]["aliases"]["9992"] = 5003

    meepo_idx = int(vocab["heroes"]["num_heroes"]) + 1
    vocab["heroes"]["num_heroes"] = meepo_idx
    vocab["heroes"]["id_to_idx"]["82"] = meepo_idx
    vocab["heroes"]["by_id"]["82"] = {
        "idx": meepo_idx,
        "id": 82,
        "short_name": "meepo",
        "display_name": "Meepo",
        "primary_attr": "agi",
        "attack_type": "Melee",
        "roles": ["Carry"],
        "skill_ability_ids": [5426, 5427, 5428, 5429],
        "talent_tiers": {"10": [], "15": [], "20": [], "25": []},
        "img": None,
        "icon": None,
    }
    for sid, nm, ult in (
        (5426, "meepo_earthbind", False),
        (5427, "meepo_poof", False),
        (5428, "meepo_ransack", False),
        (5429, "meepo_divided_we_stand", True),
    ):
        vocab["abilities"]["by_id"][str(sid)] = {
            "id": sid,
            "name": nm,
            "display_name": nm,
            "is_talent": False,
            "is_innate": False,
            "is_levelable": True,
            "is_ultimate": ult,
            "img": None,
        }

    vidx = VocabIndex(vocab)
    # Paired alias 9992 in skill_ability_ids[1] must remap cleanly to canonical slot 0 (5003)
    assert vidx.hero_skill_id_to_slot[1][9992] == 0

    mask = vidx.build_skill_mask()
    am_hidx = vidx.hero_id_to_idx[1]
    assert not bool(mask[am_hidx, :, 1].any())  # non-levelable alias slot masked at all levels
    assert not bool(mask[am_hidx, :5, 4].any())  # standard ult blocked at levels 1..5
    assert bool(mask[am_hidx, 5, 4].item())  # unlocked at level 6

    m_hidx = vidx.hero_id_to_idx[82]
    assert not bool(mask[m_hidx, :1, 3].any())  # Meepo Divided We Stand blocked at level 1
    assert bool(mask[m_hidx, 1, 3].item())  # unlocked at level 2 in 7.41f

    # Verify column pruning + pre-tensorized dataset
    shard = tmp_path / "matches_test.parquet"
    rows = [
        _make_training_row(match_id=2000 + i, start_datetime=1794580000 + i * 60) for i in range(4)
    ]
    table = pa.Table.from_pylist(rows, schema=PARQUET_ARROW_SCHEMA)
    pq.write_table(table, shard, compression="zstd")

    loaded = load_parquet_rows([shard])
    assert len(loaded) == 4
    assert "player_slots" not in loaded[0]
    assert "networth" not in loaded[0]

    ds = DotaDraftDataset(loaded, vidx, max_item_len=8)
    assert hasattr(ds, "_tensors")
    sample = ds[0]
    assert sample["hero_idx"].shape == (10,)
    assert sample["skill_targets"].dtype == torch.long


def test_per_token_item_minutes_monotonic_and_resume_last_checkpoint(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    rows = [
        _make_training_row(
            match_id=3000 + i,
            start_datetime=1794580000 + i * 600,
            radiant_win=(i % 2 == 0),
            duration_seconds=1800 + i * 120,
        )
        for i in range(10)
    ]
    ckpt_dir = tmp_path / "ckpt_resume"
    export_dir = tmp_path / "exp_resume"

    cfg_1 = TrainingConfig(
        checkpoint_dir=ckpt_dir,
        export_dir=export_dir,
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_item_len=6,
        batch_size=4,
        epochs=1,
        lr=1e-3,
        use_amp=False,
        resume=False,
    )
    res_1 = train_from_rows(rows[:8], rows[8:], sample_vocab, cfg_1)
    assert len(res_1["history"]) == 1
    assert (ckpt_dir / "last.pt").exists()

    cfg_2 = TrainingConfig(
        checkpoint_dir=ckpt_dir,
        export_dir=export_dir,
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_item_len=6,
        batch_size=4,
        epochs=2,
        lr=1e-3,
        use_amp=False,
        resume=True,
    )
    res_2 = train_from_rows(rows[:8], rows[8:], sample_vocab, cfg_2)
    assert len(res_2["history"]) == 2
    assert res_2["history"][-1]["epoch"] == 2
    assert "val_selection_score" in res_2["history"][-1]["val"]

    vidx = VocabIndex(sample_vocab)
    model = D2OracleModel(build_model_spec(vidx, cfg_2), vidx.build_skill_mask())
    model.eval()
    with torch.no_grad():
        hero_idx = torch.ones((1, 10), dtype=torch.long)
        is_rad = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.long)
        pos_idx = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]], dtype=torch.long)
        out = model.encoder.forward_with_logits(hero_idx, is_rad, pos_idx)
        mem = out["slot_memory"]
        items_in = torch.full((1, 10, 6), BOS_ITEM_ID, dtype=torch.long)
        full_out = model(hero_idx, is_rad, pos_idx, items_in)
        assert full_out["item_minutes"].shape == full_out["item_logits"].shape
        tokens, pred_mins = model.decode_items_greedy(mem, max_steps=6)
        assert tokens.shape[:2] == (1, 10)
        n_steps = tokens.shape[2]
        for s in range(10):
            active = [
                float(pred_mins[0, s, t])
                for t in range(n_steps)
                if int(tokens[0, s, t]) > EOS_ITEM_ID
            ]
            assert active == sorted(active)
            assert all(
                float(pred_mins[0, s, t]) == 0.0
                for t in range(n_steps)
                if int(tokens[0, s, t]) <= EOS_ITEM_ID
            )


def test_attribute_bonus_with_is_talent_maps_to_slot_attr_and_aid_zero_handling(
    sample_vocab: dict[str, Any],
) -> None:
    vidx = VocabIndex(sample_vocab)
    row = _make_training_row(match_id=9001, start_datetime=1794600000)
    row["ability_learn_levels"][0] = [1, 8, 12, 14, 17, 18]
    row["ability_learn_times"][0] = [60, 420, 720, 900, 1140, 1200]
    row["ability_learn_ranks"][0] = [1, 1, 1, 1, 1, 1]
    # aid=730 even with is_talent=True encodes as slot_attr;
    # aid=0 stays out of skill_targets; unmapped positive aid stays IGNORE_INDEX;
    # lvl=17 is now an active skill point level on standard heroes; talents remain decoupled.
    row["ability_learn_ids"][0] = [
        5003,
        0,
        999999,
        ATTRIBUTE_BONUS_ABILITY_ID,
        ATTRIBUTE_BONUS_ABILITY_ID,
        0,
    ]
    row["ability_learn_is_talent"][0] = [False, False, False, True, False, False]

    sample = DotaDraftDataset([row], vidx)[0]
    assert sample["skill_targets"][0, 0].item() == 0
    assert sample["skill_targets"][0, 7].item() == IGNORE_INDEX
    assert sample["skill_targets"][0, 11].item() == IGNORE_INDEX
    assert sample["skill_targets"][0, 13].item() == vidx.slot_attr
    assert sample["skill_targets"][0, 16].item() == vidx.slot_attr
    assert sample["skill_targets"][0, 17].item() == IGNORE_INDEX

    # Verify contiguous pre-7.40 shifted shard timelines automatically unshift onto 7.40+ levels:
    # 1..9 abilities, 10=skill, 11=talent, 12=skill, 13=Ult(rank2), 14..15=skills, 16=talent, 18=Ult(rank3)
    vocab_with_ult = copy.deepcopy(sample_vocab)
    vocab_with_ult["abilities"]["by_id"]["5006"]["is_ultimate"] = True
    vidx_ult = VocabIndex(vocab_with_ult)
    shifted = _make_training_row(match_id=9002, start_datetime=1794600100)
    shifted["ability_learn_ids"][0] = [
        5003,
        5004,
        5003,
        5004,
        5003,
        5006,
        5003,
        5004,
        5004,
        7314,
        1495,
        7314,
        5006,
        7314,
        7314,
        6800,
        5006,
    ]
    shifted["ability_learn_levels"][0] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18]
    shifted["ability_learn_times"][0] = list(range(60, 17 * 60 + 1, 60))
    shifted["ability_learn_ranks"][0] = [1] * 17
    shifted["ability_learn_is_talent"][0] = [i in (10, 15) for i in range(17)]
    unshifted_sample = DotaDraftDataset([shifted], vidx_ult)[0]
    assert unshifted_sample["skill_targets"][0, 9].item() == 2  # Lv 10 = 10th skill (7314)
    assert unshifted_sample["skill_targets"][0, 10].item() == 2  # Lv 11 = 11th skill (7314)
    assert unshifted_sample["skill_targets"][0, 11].item() == 3  # Lv 12 = Ult rank 2 (5006)
    assert unshifted_sample["skill_targets"][0, 17].item() == 3  # Lv 18 = Ult rank 3 (5006)
    assert unshifted_sample["talent_targets"][0, :2].tolist() == [0, 0]


def test_meepo_level2_ult_encodes_and_trains_with_finite_skill_loss(
    sample_vocab: dict[str, Any],
) -> None:
    vocab = copy.deepcopy(sample_vocab)
    meepo_idx = int(vocab["heroes"]["num_heroes"]) + 1
    vocab["heroes"]["num_heroes"] = meepo_idx
    vocab["heroes"]["id_to_idx"]["82"] = meepo_idx
    vocab["heroes"]["by_id"]["82"] = {
        "idx": meepo_idx,
        "id": 82,
        "short_name": "meepo",
        "display_name": "Meepo",
        "primary_attr": "agi",
        "attack_type": "Melee",
        "roles": ["Carry"],
        "skill_ability_ids": [5426, 5427, 5428, 5429],
        "talent_tiers": {"10": [], "15": [], "20": [], "25": []},
        "img": None,
        "icon": None,
    }
    for sid, nm, ult in (
        (5426, "meepo_earthbind", False),
        (5427, "meepo_poof", False),
        (5428, "meepo_ransack", False),
        (5429, "meepo_divided_we_stand", True),
    ):
        vocab["abilities"]["by_id"][str(sid)] = {
            "id": sid,
            "name": nm,
            "display_name": nm,
            "is_talent": False,
            "is_innate": False,
            "is_levelable": True,
            "is_ultimate": ult,
            "img": None,
        }

    vidx = VocabIndex(vocab)
    row = _make_training_row(match_id=9002, start_datetime=1794600000)
    row["hero_ids"][0] = 82
    row["ability_learn_ids"][0] = [5426, 5429, 5427, 5428]
    row["ability_learn_levels"][0] = [1, 2, 3, 4]
    row["ability_learn_ranks"][0] = [1, 1, 1, 1]
    row["ability_learn_times"][0] = [30, 58, 120, 180]
    row["ability_learn_is_talent"][0] = [False, False, False, False]

    sample = DotaDraftDataset([row], vidx)[0]
    assert sample["skill_targets"][0, 1].item() == 3  # Divided We Stand learned at level 2

    cfg = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=12,
    )
    spec = build_model_spec(vidx, cfg)
    model = D2OracleModel(spec, vidx.build_skill_mask())
    batch = {k: v.unsqueeze(0) for k, v in sample.items()}
    outputs = model(
        batch["hero_idx"],
        batch["is_radiant"],
        batch["pos_idx"],
        batch["item_input_ids"],
    )
    loss, scalars = compute_multitask_loss(outputs, batch, cfg)
    assert torch.isfinite(loss)
    assert scalars["loss_skill"] < 20.0


def test_io_wisp_tether_break_aliases_to_tether_and_never_hits_masked_slot(
    sample_vocab: dict[str, Any],
) -> None:
    vocab = copy.deepcopy(sample_vocab)
    io_idx = int(vocab["heroes"]["num_heroes"]) + 1
    vocab["heroes"]["num_heroes"] = io_idx
    vocab["heroes"]["id_to_idx"]["91"] = io_idx
    vocab["heroes"]["by_id"]["91"] = {
        "idx": io_idx,
        "id": 91,
        "short_name": "wisp",
        "display_name": "Io",
        "primary_attr": "all",
        "attack_type": "Ranged",
        "roles": ["Support"],
        "skill_ability_ids": [5485, 5486, 5487, 5488, 5489, 5490],
        "talent_tiers": {"10": [], "15": [], "20": [], "25": []},
        "img": None,
        "icon": None,
    }
    vocab["abilities"].setdefault("aliases", {})["5489"] = 5485
    for sid, nm, lvlable, ult in (
        (5485, "wisp_tether", True, False),
        (5486, "wisp_spirits", True, False),
        (5487, "wisp_overcharge", True, False),
        (5488, "wisp_relocate", True, True),
        (5489, "wisp_tether_break", False, False),
        (5490, "wisp_unaliased_innate", False, False),
    ):
        vocab["abilities"]["by_id"][str(sid)] = {
            "id": sid,
            "name": nm,
            "display_name": nm,
            "is_talent": False,
            "is_innate": False,
            "is_levelable": lvlable,
            "is_ultimate": ult,
            "img": None,
        }

    vidx = VocabIndex(vocab)
    slot_map = vidx.hero_skill_id_to_slot[91]
    assert slot_map[5485] == 0
    assert slot_map[5489] == 0
    assert 5490 not in slot_map

    row = _make_training_row(match_id=9003, start_datetime=1794600500)
    row["hero_ids"][0] = 91
    row["ability_learn_ids"][0] = [5489, 5486, 5487, 5489, 5490]
    row["ability_learn_levels"][0] = [1, 2, 3, 4, 5]
    row["ability_learn_ranks"][0] = [1, 1, 1, 2, 1]
    row["ability_learn_times"][0] = [30, 60, 120, 180, 240]
    row["ability_learn_is_talent"][0] = [False, False, False, False, False]

    sample = DotaDraftDataset([row], vidx)[0]
    assert sample["skill_targets"][0, 0].item() == 0
    assert sample["skill_targets"][0, 3].item() == 0
    assert sample["skill_targets"][0, 4].item() == -100

    cfg = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=12,
    )
    spec = build_model_spec(vidx, cfg)
    model = D2OracleModel(spec, vidx.build_skill_mask())
    batch = {k: v.unsqueeze(0) for k, v in sample.items()}
    outputs = model(
        batch["hero_idx"],
        batch["is_radiant"],
        batch["pos_idx"],
        batch["item_input_ids"],
    )
    loss, scalars = compute_multitask_loss(outputs, batch, cfg)
    assert torch.isfinite(loss)
    assert scalars["loss_skill"] < 20.0


def test_download_hf_dataset_forces_redownload_on_vocab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_vocab: dict[str, Any]
) -> None:
    import training.dataset as dataset_mod
    from shared.constants import PARQUET_SCHEMA_VERSION, VOCAB_SCHEMA_VERSION

    download_calls: list[dict[str, Any]] = []
    manifest_payload = {
        "schema_version": PARQUET_SCHEMA_VERSION,
        "parquet_schema_version": PARQUET_SCHEMA_VERSION,
        "vocab_schema_version": VOCAB_SCHEMA_VERSION,
        "game_version_id": 190,
        "game_version_name": "7.41f",
        "vocab_path": "data/gv_190_7.41f/vocab.json",
        "shards": [{"path": "data/gv_190_7.41f/shard_0000.parquet", "num_rows": 1}],
    }

    class FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def hf_hub_download(self, **kwargs: Any) -> str:
            download_calls.append(kwargs)
            target = Path(kwargs["local_dir"]) / kwargs["filename"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if kwargs["filename"] == "latest.json":
                target.write_text(json.dumps(manifest_payload), encoding="utf-8")
            elif kwargs["filename"] == "data/gv_190_7.41f/vocab.json":
                target.write_text(json.dumps(sample_vocab), encoding="utf-8")
            else:
                target.write_bytes(b"")
            return str(target)

    monkeypatch.setattr(dataset_mod, "HfApi", FakeHfApi)
    manifest, vocab, shard_paths = download_hf_dataset("rizeru/d2oracle-data", cache_dir=tmp_path)
    assert manifest["vocab_path"] == "data/gv_190_7.41f/vocab.json"
    assert vocab["schema_version"] == VOCAB_SCHEMA_VERSION
    assert len(shard_paths) == 1

    vocab_calls = [c for c in download_calls if c["filename"] == "data/gv_190_7.41f/vocab.json"]
    assert len(vocab_calls) == 1
    assert vocab_calls[0].get("force_download") is True


def test_grad_scaler_overflow_skips_scheduler_step() -> None:
    lin = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    optimizer = torch.optim.SGD(lin.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / float(step + 1))
    scaler = torch.amp.GradScaler("cpu", enabled=True)

    # Step 1: overflowing gradient -> scaler skips optimizer step, reduces scale, scheduler must NOT step.
    optimizer.zero_grad(set_to_none=True)
    overflow_loss = (lin(torch.tensor([[1e38]], dtype=torch.float32))).sum()
    stepped_overflow = _optimizer_step(
        lin, overflow_loss, optimizer, scheduler, scaler, grad_clip=1.0, use_scaler=True
    )
    assert stepped_overflow is False
    assert scaler.get_scale() < 65536.0
    assert scheduler._step_count == 1
    assert scheduler.get_last_lr()[0] == pytest.approx(0.1)
    assert lin.weight.item() == pytest.approx(1.0)

    # Step 2: normal gradient -> optimizer steps and scheduler advances cleanly.
    optimizer.zero_grad(set_to_none=True)
    normal_loss = (lin(torch.tensor([[1.0]], dtype=torch.float32))).sum()
    stepped_normal = _optimizer_step(
        lin, normal_loss, optimizer, scheduler, scaler, grad_clip=1.0, use_scaler=True
    )
    assert stepped_normal is True
    assert scheduler._step_count == 2
    assert scheduler.get_last_lr()[0] == pytest.approx(0.05)
    assert lin.weight.item() == pytest.approx(0.9)


def test_talent_overwrite_protection_and_skill_mask_clamping(
    sample_vocab: dict[str, Any],
) -> None:
    vidx = VocabIndex(sample_vocab)
    row = _make_training_row(match_id=9101, start_datetime=1794601000)
    # Hero 1 (Anti-Mage):
    # - holds lvl 5 point, levels Mana Void (5006) at index 5 (forbidden at lvl<=5 by skill_mask -> IGNORE_INDEX)
    # - picks T10=0 (1495) at lvl 10, then leftover T10=1 (966) at lvl 27 (must NOT overwrite 0)
    # - picks T15=1 (665) at lvl 15, then leftover T15=0 (6800) at lvl 28 (must NOT overwrite 1)
    row["levels"][0] = 30
    row["ability_learn_ids"][0] = [
        5003,
        5004,
        7314,
        5003,
        5006,
        5004,
        1495,
        665,
        6606,
        6012,
        966,
        6800,
    ]
    row["ability_learn_levels"][0] = [1, 2, 3, 4, 5, 6, 10, 15, 20, 25, 27, 28]
    row["ability_learn_times"][0] = list(range(60, 12 * 60 + 1, 60))
    row["ability_learn_ranks"][0] = [1] * 12
    row["ability_learn_is_talent"][0] = [
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
        True,
        True,
        True,
    ]

    ds = DotaDraftDataset([row], vidx)
    sample = ds[0]
    assert sample["talent_targets"][0, 0].item() == 0
    assert sample["talent_targets"][0, 1].item() == 1
    assert sample["talent_targets"][0, 2].item() == 0
    assert sample["talent_targets"][0, 3].item() == 0
    # Illegal held-point lvl-5 ultimate target is clamped to IGNORE_INDEX so CrossEntropy never spikes +1e4
    assert sample["skill_targets"][0, 4].item() == IGNORE_INDEX
    assert sample["skill_targets"][0, 5].item() == 1

    cfg = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=12,
    )
    model = D2OracleModel(build_model_spec(vidx, cfg), vidx.build_skill_mask())
    batch = {k: v.unsqueeze(0) for k, v in sample.items()}
    outputs = model(
        batch["hero_idx"], batch["is_radiant"], batch["pos_idx"], batch["item_input_ids"]
    )
    loss, scalars = compute_multitask_loss(outputs, batch, cfg)
    assert torch.isfinite(loss)
    assert scalars["loss_skill"] < 20.0
    assert scalars["loss_talent"] < 10.0


def test_infer_zero_talent_tiers_and_recovery_without_val_leakage(
    sample_vocab: dict[str, Any],
) -> None:
    vocab = copy.deepcopy(sample_vocab)
    h12_idx = int(vocab["heroes"]["num_heroes"]) + 1
    vocab["heroes"]["num_heroes"] = h12_idx
    vocab["heroes"]["id_to_idx"]["12"] = h12_idx
    vocab["heroes"]["idx_to_id"].append(12)
    vocab["heroes"]["by_id"]["12"] = {
        "idx": h12_idx,
        "id": 12,
        "short_name": "phantom_lancer",
        "display_name": "Phantom Lancer",
        "primary_attr": "agi",
        "attack_type": "Melee",
        "roles": ["Carry"],
        "skill_ability_ids": [5003, 5004, 7314, 5006],
        "talent_tiers": {
            "10": [9101, 9102],
            "15": [9103, 9104],
            "20": [9105, 9106],
            "25": [9107, 9108],
        },
        "img": None,
        "icon": None,
    }
    for tid in range(9101, 9109):
        vocab["abilities"]["by_id"][str(tid)] = {
            "id": tid,
            "name": f"special_bonus_pl_{tid}",
            "display_name": f"PL Talent {tid}",
            "is_talent": True,
            "is_innate": False,
            "is_levelable": False,
            "is_ultimate": False,
            "img": None,
        }

    # Add full T15/T20/T25 on Largo (155) only to verify val_rows never leak into zero_tiers
    vocab["heroes"]["by_id"]["155"]["talent_tiers"] = {
        "10": [8001, 8002],
        "15": [8003, 8004],
        "20": [8005, 8006],
        "25": [8007, 8008],
    }
    for tid in range(8003, 8009):
        vocab["abilities"]["by_id"][str(tid)] = {
            "id": tid,
            "name": f"special_bonus_largo_{tid}",
            "display_name": f"Largo {tid}",
            "is_talent": True,
            "is_innate": False,
            "is_levelable": False,
            "is_ultimate": False,
            "img": None,
        }

    vidx = VocabIndex(vocab)
    train_rows = []
    for i in range(16):
        r = _make_training_row(match_id=9200 + i, start_datetime=1794602000 + i * 60)
        # Keep only one AM slot (0) and one Hero-12 slot (2); remaining slots are Largo (155) with full choices
        r["hero_ids"] = [1, 155, 12, 155, 155, 155, 155, 155, 155, 155]
        # Slot 0: AM with T10=[0: 16], T15=both, T20=[0: 2] (<15 -> must NOT be marked), T25=both, aid=0 at lvl>=10
        am_ab = [5003, 1495, 6800 if i % 2 == 0 else 665, 6012 if i % 2 == 0 else 6353, 0]
        am_lvl = [1, 10, 15, 25, 11]
        if i < 2:
            am_ab.append(6606)
            am_lvl.append(20)
        r["ability_learn_ids"][0] = am_ab
        r["ability_learn_levels"][0] = am_lvl
        r["ability_learn_times"][0] = [60 * j for j in range(1, len(am_ab) + 1)]
        r["ability_learn_ranks"][0] = [1] * len(am_ab)
        r["ability_learn_is_talent"][0] = [False] * len(am_ab)

        # Slot 2: Hero 12 (PL-like): aid=0 occurs across Tiers 0/1/2 (lvl 11, 15, 21), T25 observed both
        r["ability_learn_ids"][2] = [5003, 9101, 0, 0, 9105, 0, 9107 if i % 2 == 0 else 9108]
        r["ability_learn_levels"][2] = [1, 10, 11, 15, 20, 21, 25]
        r["ability_learn_times"][2] = [60, 600, 660, 900, 1200, 1260, 1500]
        r["ability_learn_ranks"][2] = [1] * 7
        r["ability_learn_is_talent"][2] = [False, True, False, False, True, False, True]

        # All Largo slots observe both choices cleanly across all 4 tiers in train (no aid=0)
        for s_l in (1, 3, 4, 5, 6, 7, 8, 9):
            c = i % 2
            r["ability_learn_ids"][s_l] = [1659, 8001 + c, 8003 + c, 8005 + c, 8007 + c]
            r["ability_learn_levels"][s_l] = [1, 10, 15, 20, 25]
            r["ability_learn_times"][s_l] = [60, 600, 900, 1200, 1500]
            r["ability_learn_ranks"][s_l] = [1] * 5
            r["ability_learn_is_talent"][s_l] = [False, True, True, True, True]
        train_rows.append(r)

    # Validation row tries to inject aid=0 on Largo (155) ONLY in val -> must NOT enter infer_zero_talent_tiers(train_rows)
    val_row = _make_training_row(match_id=9900, start_datetime=1794609000)
    val_row["ability_learn_ids"][1] = [1659, 0, 0, 0, 0, 0]
    val_row["ability_learn_levels"][1] = [1, 10, 15, 20, 25, 26]
    val_row["ability_learn_times"][1] = [60, 600, 900, 1200, 1500, 1600]
    val_row["ability_learn_ranks"][1] = [1] * 6
    val_row["ability_learn_is_talent"][1] = [False] * 6

    zero_tiers = infer_zero_talent_tiers(train_rows, vidx)
    assert zero_tiers[1] == {0: 0}
    assert zero_tiers[12] == {0: 0, 1: None, 2: 0}
    assert 155 not in zero_tiers

    # Test recovery on sequential hero 12 + lvl 27/28 leftover protection
    seq_row = _make_training_row(match_id=9950, start_datetime=1794610000)
    seq_row["hero_ids"][0] = 12
    seq_row["levels"][0] = 30
    seq_row["ability_learn_ids"][0] = [5003, 0, 0, 0, 9108, 9101, 9105]
    seq_row["ability_learn_levels"][0] = [1, 10, 15, 20, 25, 27, 28]
    seq_row["ability_learn_times"][0] = [60 * j for j in range(1, 8)]
    seq_row["ability_learn_ranks"][0] = [1] * 7
    seq_row["ability_learn_is_talent"][0] = [False] * 7

    # Test ambiguous multi-candidate aid=0 when lvl 15 picks aid=0 before lvl 10 was picked
    amb_row = _make_training_row(match_id=9951, start_datetime=1794610100)
    amb_row["hero_ids"][0] = 12
    amb_row["ability_learn_ids"][0] = [5003, 0, 0, 0]
    amb_row["ability_learn_levels"][0] = [1, 15, 16, 20]
    amb_row["ability_learn_times"][0] = [60, 900, 960, 1200]
    amb_row["ability_learn_ranks"][0] = [1] * 4
    amb_row["ability_learn_is_talent"][0] = [False] * 4

    ds = DotaDraftDataset([seq_row, amb_row], vidx, zero_talent_tiers=zero_tiers)
    s0 = ds[0]
    # T10 -> 1 (from aid=0, protected against lvl 27 leftover 9101), T15 -> IGNORE (both missing), T20 -> 1, T25 -> 1
    assert s0["talent_targets"][0].tolist() == [1, IGNORE_INDEX, 1, 1]
    assert s0["skill_targets"][0, 0].item() == 0
    assert s0["skill_targets"][0, 9].item() == IGNORE_INDEX
    assert s0["skill_targets"][0, 14].item() == IGNORE_INDEX

    s1 = ds[1]
    # Ambiguous lvl 15 consumes slot 0 (stays IGNORE), lvl 16 resolves [1] (both missing -> IGNORE), lvl 20 resolves T20=1
    assert s1["talent_targets"][0].tolist() == [IGNORE_INDEX, IGNORE_INDEX, 1, IGNORE_INDEX]


def test_io_wisp_spirits_subabilities_fallback_when_missing_from_vocab_by_id(
    sample_vocab: dict[str, Any],
) -> None:
    vocab = copy.deepcopy(sample_vocab)
    io_idx = int(vocab["heroes"]["num_heroes"]) + 1
    vocab["heroes"]["num_heroes"] = io_idx
    vocab["heroes"]["id_to_idx"]["91"] = io_idx
    vocab["heroes"]["idx_to_id"].append(91)
    vocab["heroes"]["by_id"]["91"] = {
        "idx": io_idx,
        "id": 91,
        "short_name": "wisp",
        "display_name": "Io",
        "primary_attr": "all",
        "attack_type": "Ranged",
        "roles": ["Support"],
        "skill_ability_ids": [5485, 5486, 5487, 5488],
        "talent_tiers": {"10": [], "15": [], "20": [], "25": []},
        "img": None,
        "icon": None,
    }
    # Deliberately omit 5490 (wisp_spirits_in) and 5493 (wisp_spirits_out) from abilities.by_id & aliases
    for sid, nm, lvlable, ult in (
        (5485, "wisp_tether", True, False),
        (5486, "wisp_spirits", True, False),
        (5487, "wisp_overcharge", True, False),
        (5488, "wisp_relocate", True, True),
    ):
        vocab["abilities"]["by_id"][str(sid)] = {
            "id": sid,
            "name": nm,
            "display_name": nm,
            "is_talent": False,
            "is_innate": False,
            "is_levelable": lvlable,
            "is_ultimate": ult,
            "img": None,
        }

    vidx = VocabIndex(vocab)
    slot_map = vidx.hero_skill_id_to_slot[91]
    assert slot_map[5486] == 1
    assert slot_map[5490] == 1
    assert slot_map[5493] == 1

    row = _make_training_row(match_id=9301, start_datetime=1794603000)
    row["hero_ids"][0] = 91
    row["ability_learn_ids"][0] = [5485, 5490, 5493, 5487, 5488]
    row["ability_learn_levels"][0] = [1, 2, 3, 4, 6]
    row["ability_learn_times"][0] = [30, 60, 120, 180, 360]
    row["ability_learn_ranks"][0] = [1] * 5
    row["ability_learn_is_talent"][0] = [False] * 5

    sample = DotaDraftDataset([row], vidx)[0]
    assert sample["skill_targets"][0, 1].item() == 1
    assert sample["skill_targets"][0, 2].item() == 1
    assert sample["skill_targets"][0, 5].item() == 3


def test_train_from_rows_uses_train_only_zero_talent_tiers_finite_losses(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    rows = [
        _make_training_row(match_id=9400 + i, start_datetime=1794604000 + i * 60) for i in range(18)
    ]
    # Mark held lvl-5 ult + aid=0 talent in training rows to ensure finite losses end-to-end
    rows[0]["ability_learn_ids"][0][4] = 5006
    train_rows, val_rows = split_rows_train_val(rows, val_split=0.1, seed=42)

    cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        batch_size=8,
        epochs=1,
        use_amp=False,
    )
    res = train_from_rows(train_rows, val_rows, sample_vocab, cfg)
    val_stats = res["history"][-1]["val"]
    assert all(torch.isfinite(torch.tensor(v)) for v in val_stats.values())
    assert val_stats["loss_skill"] < 20.0
    assert val_stats["loss_talent"] < 10.0


def test_loser_build_weight_and_win_label_smoothing(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    rows = [
        _make_training_row(match_id=9500, start_datetime=1794605000, radiant_win=True),
        _make_training_row(match_id=9501, start_datetime=1794605100, radiant_win=False),
    ]
    vidx = VocabIndex(sample_vocab)
    ds = DotaDraftDataset(rows, vidx, max_item_len=8)
    batch = {k: torch.stack([ds[0][k], ds[1][k]], dim=0) for k in ds[0]}

    cfg_base = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        use_amp=False,
        loser_build_weight=0.0,
        win_label_smoothing=0.0,
    )
    spec = build_model_spec(vidx, cfg_base)
    skill_mask = vidx.build_skill_mask()
    model = D2OracleModel(spec, skill_mask)
    model.eval()
    with torch.no_grad():
        outputs = model(
            batch["hero_idx"],
            batch["is_radiant"],
            batch["pos_idx"],
            batch["item_input_ids"],
        )

    perturbed = {k: v.clone() for k, v in outputs.items()}
    # Match 0 winner=Radiant(0..4), loser=Dire(5..9); Match 1 winner=Dire(5..9), loser=Radiant(0..4)
    loser_slots = [slice(5, 10), slice(0, 5)]
    loser_teams = [1, 0]
    for b_idx, (sl, tm) in enumerate(zip(loser_slots, loser_teams, strict=True)):
        perturbed["item_logits"][b_idx, sl, :, 0] += 5.0
        perturbed["skill_logits"][b_idx, sl, :, 0] += 5.0
        perturbed["talent_logits"][b_idx, sl, :, 0] += 5.0
        perturbed["econ_kda_quantiles"][b_idx, sl] += 500.0
        perturbed["item_minutes"][b_idx, sl] += 20.0
        perturbed["combat_rates"][b_idx, sl] += 400.0
        perturbed["combat_share_logits"][b_idx, tm, 0] += 5.0

    _, sc_zero_clean = compute_multitask_loss(outputs, batch, cfg_base)
    _, sc_zero_pert = compute_multitask_loss(perturbed, batch, cfg_base)
    # Discrete build heads must ignore losing slots when loser_build_weight=0.0
    for key in ("loss_item_ce", "loss_skill", "loss_talent"):
        assert sc_zero_pert[key] == pytest.approx(sc_zero_clean[key], abs=1e-6)
    # Continuous match-context heads still see losing slots identically across loser_build_weight
    for key in ("loss_econ_kda", "loss_item_time", "loss_combat_rate", "loss_combat_share"):
        assert sc_zero_pert[key] != pytest.approx(sc_zero_clean[key], abs=1e-3)

    cfg_35 = TrainingConfig(
        checkpoint_dir=cfg_base.checkpoint_dir,
        data_dir=cfg_base.data_dir,
        export_dir=cfg_base.export_dir,
        max_item_len=8,
        loser_build_weight=0.35,
        win_label_smoothing=0.0,
    )
    cfg_100 = TrainingConfig(
        checkpoint_dir=cfg_base.checkpoint_dir,
        data_dir=cfg_base.data_dir,
        export_dir=cfg_base.export_dir,
        max_item_len=8,
        loser_build_weight=1.0,
        win_label_smoothing=0.0,
    )
    _, sc_35_clean = compute_multitask_loss(outputs, batch, cfg_35)
    _, sc_35_pert = compute_multitask_loss(perturbed, batch, cfg_35)
    _, sc_100_pert = compute_multitask_loss(perturbed, batch, cfg_100)
    for key in ("loss_econ_kda", "loss_item_time", "loss_combat_rate", "loss_combat_share"):
        assert sc_35_pert[key] == pytest.approx(sc_zero_pert[key], abs=1e-6)
        assert sc_100_pert[key] == pytest.approx(sc_zero_pert[key], abs=1e-6)
    for key in ("loss_item_ce", "loss_skill", "loss_talent"):
        assert sc_zero_pert[key] != pytest.approx(sc_35_pert[key], abs=1e-4)
        assert sc_35_pert[key] != pytest.approx(sc_100_pert[key], abs=1e-4)
        assert sc_35_pert[key] != pytest.approx(sc_35_clean[key], abs=1e-4)

    cfg_smooth = TrainingConfig(
        checkpoint_dir=cfg_base.checkpoint_dir,
        data_dir=cfg_base.data_dir,
        export_dir=cfg_base.export_dir,
        max_item_len=8,
        loser_build_weight=0.35,
        win_label_smoothing=0.02,
    )
    outputs_win = {k: v.clone() for k, v in outputs.items()}
    outputs_win["win_logit"] = torch.tensor([[3.0], [-3.0]], dtype=torch.float32)
    _, sc_win_unsmoothed = compute_multitask_loss(outputs_win, batch, cfg_base)
    _, sc_smooth = compute_multitask_loss(outputs_win, batch, cfg_smooth)
    target_smooth = batch["radiant_win"].float() * 0.98 + 0.5 * 0.02
    expected_win = torch.nn.functional.binary_cross_entropy_with_logits(
        outputs_win["win_logit"].squeeze(-1).float(), target_smooth
    ).item()
    assert sc_smooth["loss_win"] == pytest.approx(expected_win, abs=1e-6)
    assert sc_smooth["loss_win"] > sc_win_unsmoothed["loss_win"] + 1e-2


def test_team_relative_scenario_flips_dire_and_lane_mapping(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    vidx = VocabIndex(sample_vocab)
    cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
    )
    spec = build_model_spec(vidx, cfg)
    encoder = D2OracleEncoder(spec, vidx.build_skill_mask())
    assert encoder.SCENARIO_DIM == 16
    assert encoder.rad_pos_to_lane.tolist() == [2, 1, 0, 0, 2]
    assert not hasattr(encoder, "dire_pos_to_lane")

    scen_win = torch.tensor([[0.72]], dtype=torch.float32)
    dur_norm = torch.tensor([[0.25]], dtype=torch.float32)
    scen_lanes = torch.tensor(
        [
            [
                [0.80, 0.15, 0.05],  # Top: [Rad, Even, Dire]
                [0.20, 0.50, 0.30],  # Mid
                [0.10, 0.20, 0.70],  # Bot
            ]
        ],
        dtype=torch.float32,
    )
    lead10_norm = torch.tensor([[1.4, -0.6]], dtype=torch.float32)
    is_radiant = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.long)
    pos_idx = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]], dtype=torch.long)

    vec = encoder._build_team_relative_scenario(
        scen_win, dur_norm, scen_lanes, lead10_norm, is_radiant, pos_idx
    )
    assert vec.shape == (1, 10, 16)
    # own_win
    assert torch.allclose(vec[0, :5, 0], torch.full((5,), 0.72), atol=1e-6)
    assert torch.allclose(vec[0, 5:, 0], torch.full((5,), 0.28), atol=1e-6)
    # dur_norm
    assert torch.allclose(vec[0, :, 1], torch.full((10,), 0.25), atol=1e-6)
    # own_lanes flattened [9] in canonical [Own_Offlane, Mid, Own_Safelane] order
    rad_lanes_exp = torch.tensor([0.80, 0.15, 0.05, 0.20, 0.50, 0.30, 0.10, 0.20, 0.70])
    dire_lanes_exp = torch.tensor([0.70, 0.20, 0.10, 0.30, 0.50, 0.20, 0.05, 0.15, 0.80])
    for s in range(5):
        assert torch.allclose(vec[0, s, 2:11], rad_lanes_exp, atol=1e-6)
    for s in range(5, 10):
        assert torch.allclose(vec[0, s, 2:11], dire_lanes_exp, atol=1e-6)
    # own_lead10
    assert torch.allclose(vec[0, :5, 11:13], torch.tensor([[1.4, -0.6]]).expand(5, 2), atol=1e-6)
    assert torch.allclose(vec[0, 5:, 11:13], torch.tensor([[-1.4, 0.6]]).expand(5, 2), atol=1e-6)
    # own_slot_lane: Rad [Bot, Mid, Top, Top, Bot], Dire [Top, Mid, Bot, Bot, Top] flipped for Dire
    expected_slot_lanes = torch.tensor(
        [
            [0.10, 0.20, 0.70],  # Rad P1 Safe -> Bot
            [0.20, 0.50, 0.30],  # Rad P2 Mid -> Mid
            [0.80, 0.15, 0.05],  # Rad P3 Off -> Top
            [0.80, 0.15, 0.05],  # Rad P4 Soft -> Top
            [0.10, 0.20, 0.70],  # Rad P5 Hard -> Bot
            [0.05, 0.15, 0.80],  # Dire P1 Safe -> Top (Dire view)
            [0.30, 0.50, 0.20],  # Dire P2 Mid -> Mid (Dire view)
            [0.70, 0.20, 0.10],  # Dire P3 Off -> Bot (Dire view)
            [0.70, 0.20, 0.10],  # Dire P4 Soft -> Bot (Dire view)
            [0.05, 0.15, 0.80],  # Dire P5 Hard -> Top (Dire view)
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(vec[0, :, 13:16], expected_slot_lanes, atol=1e-6)


def test_causal_skill_head_masking_and_causality(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    torch.manual_seed(7)
    vidx = VocabIndex(sample_vocab)
    cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        use_amp=False,
    )
    spec = build_model_spec(vidx, cfg)
    skill_mask = vidx.build_skill_mask()
    model = D2OracleModel(spec, skill_mask)
    assert isinstance(model.encoder.skill_head, CausalSkillHead)

    # Activate delta_head from zero-init so causal cross-level coupling is exercised
    torch.nn.init.normal_(model.encoder.skill_head.delta_head.weight, std=0.25)
    torch.nn.init.normal_(model.encoder.skill_head.delta_head.bias, std=0.05)
    model.eval()

    bsz = 2
    hero_idx = torch.tensor([[1, 2, 1, 2, 1, 2, 1, 2, 1, 2]] * bsz, dtype=torch.long)
    is_radiant = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]] * bsz, dtype=torch.long)
    pos_idx = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]] * bsz, dtype=torch.long)

    with torch.no_grad():
        cond_mem = torch.randn(bsz, 10, spec.d_model)
        valid_a = model.encoder.skill_mask_valid[hero_idx].clone()
        bias_a = model.encoder.skill_mask_bias[hero_idx].clone()

        valid_future = valid_a.clone()
        bias_future = bias_a.clone()
        # Perturb only level 16 (index 15)
        valid_future[:, :, 15, :] = 0.0
        valid_future[:, :, 15, 0] = 1.0
        bias_future[:, :, 15, :] = -1e4
        bias_future[:, :, 15, 0] = 0.0

        out_a = model.encoder.skill_head(cond_mem, valid_a, bias_a)
        out_future = model.encoder.skill_head(cond_mem, valid_future, bias_future)
        assert out_a.shape == (bsz, 10, 18, spec.num_skill_classes)
        assert torch.allclose(out_a[:, :, :15, :], out_future[:, :, :15, :], atol=1e-6)

        valid_past = valid_a.clone()
        bias_past = bias_a.clone()
        # Perturb level 1 (index 0): force different skill availability at level 1
        valid_past[:, :, 0, :] = 0.0
        valid_past[:, :, 0, 1] = 1.0
        bias_past[:, :, 0, :] = -1e4
        bias_past[:, :, 0, 1] = 0.0
        out_past = model.encoder.skill_head(cond_mem, valid_past, bias_past)
        assert (out_a[:, :, 1:, :] - out_past[:, :, 1:, :]).abs().max().item() > 1e-4

        enc_out = model.encoder.forward_with_logits(hero_idx, is_radiant, pos_idx)
        illegal_mask = ~(skill_mask[hero_idx])
        assert illegal_mask.any()
        assert enc_out["skill_logits"].masked_select(illegal_mask).max().item() < -1e3
        dur_zero = torch.zeros(bsz, dtype=torch.float32)
        enc_tuple = model.encoder(hero_idx, is_radiant, pos_idx, dur_zero)
        assert torch.allclose(enc_tuple[7], enc_out["skill_logits"], atol=1e-6)


def test_streaming_datasets_bit_equivalent_to_classic_and_train_from_shards(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    rows_raw: list[dict[str, Any]] = []
    for i in range(25):
        row = _make_training_row(
            match_id=9600 + i,
            start_datetime=1794620000
            - i * 120,  # Intentionally descending to test chronological sort
            is_pro=(i % 4 == 0),
        )
        # Replace tier-0 talent (index 6 at level 10) with aid=0 for hero 1 on every row so
        # train-only infer_zero_talent_tiers satisfies min_hero_aid0 & min_seen across shards
        for s_idx, hid in enumerate(row["hero_ids"]):
            if hid == 1:
                row["ability_learn_ids"][s_idx][6] = 0
        rows_raw.append(row)

    # Inject duplicate match_id across shards with different duration to test identical dedup behavior
    dup_row = copy.deepcopy(rows_raw[0])
    dup_row["duration_seconds"] = 3333
    shard0_rows = rows_raw[:8]
    shard1_rows = rows_raw[8:17]
    shard2_rows = [*rows_raw[17:], dup_row]

    shard_paths: list[Path] = []
    for idx, srows in enumerate([shard0_rows, shard1_rows, shard2_rows]):
        spath = tmp_path / f"shard_{idx:04d}.parquet"
        table = pa.Table.from_pylist(srows, schema=PARQUET_ARROW_SCHEMA)
        pq.write_table(table, spath)
        shard_paths.append(spath)

    vidx = VocabIndex(sample_vocab)
    classic_rows = load_parquet_rows(shard_paths)
    train_rows, val_rows = split_rows_train_val(classic_rows, val_split=0.2, seed=123)
    unique_classic = train_rows + val_rows
    classic_tiers = infer_zero_talent_tiers(train_rows, vidx)
    assert classic_tiers
    classic_train = DotaDraftDataset(
        train_rows, vidx, max_item_len=8, pro_sample_weight=1.5, zero_talent_tiers=classic_tiers
    )
    classic_val = DotaDraftDataset(
        val_rows, vidx, max_item_len=8, pro_sample_weight=1.0, zero_talent_tiers=classic_tiers
    )

    bundle = build_streaming_datasets(
        shard_paths, vidx, val_split=0.2, seed=123, max_item_len=8, pro_sample_weight=1.5
    )
    assert bundle.zero_talent_tiers == classic_tiers
    assert bundle.num_total == len(unique_classic) == 25
    assert bundle.num_pro == sum(1 for r in unique_classic if r["is_pro"])
    assert bundle.val_ds is not None
    assert len(bundle.train_ds) == len(classic_train)
    assert len(bundle.val_ds) == len(classic_val)

    for key in classic_train._tensors:
        assert torch.equal(bundle.train_ds._tensors[key], classic_train._tensors[key]), (
            f"train mismatch {key}"
        )
        assert torch.equal(bundle.val_ds._tensors[key], classic_val._tensors[key]), (
            f"val mismatch {key}"
        )

    cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        batch_size=8,
        epochs=1,
        val_split=0.2,
        seed=123,
        use_amp=False,
    )
    res = train_from_shards(
        shard_paths,
        sample_vocab,
        cfg,
        manifest={"game_version_id": 190, "game_version_name": "7.41f"},
    )
    assert res["sample_match"] is not None
    assert int(res["sample_match"]["match_id"]) >= 9600
    val_stats = res["history"][-1]["val"]
    assert all(torch.isfinite(torch.tensor(v)) for v in val_stats.values())


def test_resume_rejects_stale_encoder_arch_version_and_selection_score(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    vidx = VocabIndex(sample_vocab)
    cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        batch_size=8,
        epochs=1,
        use_amp=False,
        resume=False,
    )
    spec_dict = build_model_spec(vidx, cfg).to_dict()
    assert spec_dict["encoder_arch_version"] == ENCODER_ARCH_VERSION

    missing_arch = dict(spec_dict)
    missing_arch.pop("encoder_arch_version")
    with pytest.raises(ValueError, match="encoder_arch_version"):
        ModelSpec.from_dict(missing_arch)

    stale_arch = dict(spec_dict)
    stale_arch["encoder_arch_version"] = ENCODER_ARCH_VERSION - 1
    with pytest.raises(ValueError, match="encoder_arch_version"):
        ModelSpec.from_dict(stale_arch)

    rows = [
        _make_training_row(match_id=9700 + i, start_datetime=1794630000 + i * 60) for i in range(12)
    ]
    train_rows, val_rows = split_rows_train_val(rows, val_split=0.2, seed=42)
    train_from_rows(train_rows, val_rows, sample_vocab, cfg)

    last_pt = cfg.checkpoint_dir / "last.pt"
    orig_ckpt = torch.load(last_pt, map_location="cpu", weights_only=True)

    # Case A: stale encoder_arch_version in saved spec
    bad_spec_ckpt = copy.deepcopy(orig_ckpt)
    bad_spec_ckpt["spec"]["encoder_arch_version"] = ENCODER_ARCH_VERSION - 1
    torch.save(bad_spec_ckpt, last_pt)
    cfg_resume = TrainingConfig(
        checkpoint_dir=cfg.checkpoint_dir,
        data_dir=cfg.data_dir,
        export_dir=cfg.export_dir,
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        batch_size=8,
        epochs=2,
        use_amp=False,
        resume=True,
    )
    with pytest.raises(ValueError, match="encoder_arch_version"):
        train_from_rows(train_rows, val_rows, sample_vocab, cfg_resume)

    # Case B: matching spec metadata, corrupted state_dict shape -> clean ValueError instead of RuntimeError
    bad_weights_ckpt = copy.deepcopy(orig_ckpt)
    assert "encoder.fm_h_bias.weight" in bad_weights_ckpt["model_state_dict"]
    bad_weights_ckpt["model_state_dict"]["encoder.fm_h_bias.weight"] = torch.zeros(1, 1)
    torch.save(bad_weights_ckpt, last_pt)
    with pytest.raises(ValueError, match="resume=False"):
        train_from_rows(train_rows, val_rows, sample_vocab, cfg_resume)

    # Verify _compute_val_selection_score tracks all 11 losses with exact expected weights
    assert _compute_val_selection_score({}) == 0.0
    expected_weights = {
        "loss_win": 2.0,
        "loss_duration": 1.5,
        "loss_lanes": 0.8,
        "loss_lead10": 0.4,
        "loss_combat_rate": 0.25,
        "loss_combat_share": 0.35,
        "loss_econ_kda": 0.30,
        "loss_item_ce": 0.20,
        "loss_item_time": 0.20,
        "loss_skill": 0.30,
        "loss_talent": 0.25,
    }
    for key, w in expected_weights.items():
        assert _compute_val_selection_score({key: 1.0}) == pytest.approx(w, abs=1e-7)


def test_causal_skill_head_zeros_skipped_level_phantom_ranks_and_zero_talent_tier_window(
    sample_vocab: dict[str, Any],
) -> None:
    # 1. CausalSkillHead must produce zero base_probs contribution on fully masked skipped levels (idx 16)
    head = CausalSkillHead(d_model=16, num_skill_classes=6, d_skill=16, nhead=2, dropout=0.0)
    head.eval()
    valid_mask = torch.ones((1, 1, 18, 6), dtype=torch.float32)
    valid_mask[:, :, 16, :] = 0.0  # Skipped level 17
    bias_mask = torch.where(valid_mask > 0.5, 0.0, -1e4)

    captured_prev_ranks: list[torch.Tensor] = []

    def _capture_hook(_mod: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        captured_prev_ranks.append(inputs[0].detach().clone())

    handle = head.prob_rank_proj.register_forward_pre_hook(_capture_hook)
    try:
        with torch.no_grad():
            head(torch.randn(1, 1, 16), valid_mask, bias_mask)
    finally:
        handle.remove()

    cat_in = captured_prev_ranks[0][0]  # [18, 12] = [base_probs(6), prev_ranks(6)]
    assert torch.allclose(cat_in[16, :6], torch.zeros(6), atol=1e-7)
    # Every class probability sums cleanly: prev_ranks sum across classes equals number of *active* prior levels / 4
    # At idx 17 (level 18), exactly 16 prior levels are active (0..15), NOT 17 -> sum == 16 / 4 == 4.0
    assert float(cat_in[17, 6:].sum().item()) == pytest.approx(4.0, abs=1e-5)

    # 2. aid=0 occurring only at level 25 (Tier 3) must NOT falsely infer Tier 2 (level 20) as single-choice aid=0
    vocab = copy.deepcopy(sample_vocab)
    vocab["heroes"]["by_id"]["12"] = {
        "idx": 3,
        "id": 12,
        "short_name": "phantom_lancer",
        "display_name": "Phantom Lancer",
        "primary_attr": "agi",
        "attack_type": "Melee",
        "roles": ["Carry"],
        "skill_ability_ids": [5003, 5004, 5005, 5006],
        "talent_tiers": {
            "10": [9101, 9102],
            "15": [9103, 9104],
            "20": [9105, 9106],
            "25": [9107, 9108],
        },
        "img": None,
        "icon": None,
    }
    vocab["heroes"]["id_to_idx"]["12"] = 3
    vocab["heroes"]["num_heroes"] = 3
    for tid, name in (
        (9101, "t10_l"),
        (9102, "t10_r"),
        (9103, "t15_l"),
        (9104, "t15_r"),
        (9105, "t20_l"),
        (9106, "t20_r"),
        (9107, "t25_l"),
        (9108, "t25_r"),
    ):
        vocab["abilities"]["by_id"][str(tid)] = {
            "id": tid,
            "name": name,
            "display_name": name,
            "is_talent": True,
            "img": None,
        }
    vidx = VocabIndex(vocab)
    rows = []
    for i in range(18):
        r = _make_training_row(match_id=88000 + i, start_datetime=1794600000 + i * 60)
        r["hero_ids"][0] = 12
        # Seen T20 choice 0 >= 15 times, while aid=0 appears ONLY at lvl=25 (Tier 3), never lvl 20..24
        r["ability_learn_ids"][0] = [5003, 9101, 9103, 9105, 0]
        r["ability_learn_levels"][0] = [1, 10, 15, 20, 25]
        r["ability_learn_times"][0] = [60, 600, 900, 1200, 1500]
        r["ability_learn_ranks"][0] = [1] * 5
        r["ability_learn_is_talent"][0] = [False, True, True, True, False]
        rows.append(r)

    tiers = infer_zero_talent_tiers(rows, vidx)
    assert 2 not in (tiers.get(12) or {})
    assert tiers.get(12) == {3: None}


def test_tensor_batch_loader_and_pro_val_min_count_zero_leakage(
    sample_vocab: dict[str, Any],
) -> None:
    vidx = VocabIndex(sample_vocab)
    rows = [
        _make_training_row(
            match_id=98000 + i,
            start_datetime=1794640000 + i * 60,
            is_pro=(i < 24),
        )
        for i in range(250)
    ]
    train_rows, val_rows = split_rows_train_val(rows, val_split=0.1, seed=42, pro_val_min_count=10)
    train_ids = {int(r["match_id"]) for r in train_rows}
    val_ids = {int(r["match_id"]) for r in val_rows}
    assert train_ids.isdisjoint(val_ids)
    assert sum(1 for r in val_rows if r["is_pro"]) >= 4

    ds = DotaDraftDataset(train_rows[:17], vidx, max_item_len=8)
    seq_loader = TensorBatchLoader(ds, batch_size=5, shuffle=False)
    batches = list(seq_loader)
    assert [int(b["hero_idx"].shape[0]) for b in batches] == [5, 5, 5, 2]
    rebuilt = torch.cat([b["hero_idx"] for b in batches], dim=0)
    assert torch.equal(rebuilt, torch.stack([ds[i]["hero_idx"] for i in range(17)], dim=0))

    shuf_loader = TensorBatchLoader(ds, batch_size=5, shuffle=True, seed=9)
    shuf_wins = torch.cat([b["radiant_win"] for b in shuf_loader], dim=0)
    assert shuf_wins.numel() == 17


def test_stage1_pairwise_symmetry_freeze_isolation_and_two_phase_resume(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    vidx = VocabIndex(sample_vocab)
    cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt_two_phase",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.1,
        max_item_len=8,
        stage1_pair_dim=8,
        stage1_pair_dropout=0.2,
        use_stage2_block=True,
        eos_logit_penalty=0.75,
        batch_size=8,
        epochs=4,
        two_phase=True,
        stage1_epochs=2,
        lr=1e-3,
        use_amp=False,
        resume=True,
    )
    spec = build_model_spec(vidx, cfg)
    model = D2OracleModel(spec, vidx.build_skill_mask())
    model.eval()

    # Check BilinearFM + full Stage-1 side-equivariance under Radiant<->Dire team swap & <PAD> masking
    hero_a = torch.tensor([[1, 2, 1, 2, 0, 2, 1, 2, 0, 1]], dtype=torch.long)
    rad_a = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.long)
    pos_a = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]], dtype=torch.long)

    hero_b = torch.cat([hero_a[:, 5:], hero_a[:, :5]], dim=1)
    rad_b = rad_a.clone()
    pos_b = torch.cat([pos_a[:, 5:], pos_a[:, :5]], dim=1)

    with torch.no_grad():
        torch.nn.init.normal_(model.encoder.fm_h_bias.weight, std=0.4)
        torch.nn.init.normal_(model.encoder.fm_hp_bias.weight, std=0.4)
        if model.encoder.win_res_mlp is not None:
            torch.nn.init.normal_(model.encoder.win_res_mlp[-1].weight, std=0.1)
        p_a = model.encoder.compute_fm_win_logit(hero_a, rad_a, pos_a, include_map_bias=False)
        p_b = model.encoder.compute_fm_win_logit(hero_b, rad_b, pos_b, include_map_bias=False)
        assert torch.allclose(p_a, -p_b, atol=1e-5)

        s1_a = model.forward_stage1(hero_a, rad_a, pos_a)
        s1_b = model.forward_stage1(hero_b, rad_b, pos_b)
        assert torch.allclose(s1_a["win_logit"], -s1_b["win_logit"], atol=1e-5)
        assert torch.allclose(s1_a["duration_quantiles"], s1_b["duration_quantiles"], atol=1e-5)
        assert torch.allclose(s1_a["lead10"], -s1_b["lead10"], atol=1e-4)
        # Swapping teams mirrors Top<->Bot lanes and flips Rad<->Dire classes [2, 1, 0]
        assert torch.allclose(
            s1_b["lane_probs"][:, 0], s1_a["lane_probs"][:, 2, [2, 1, 0]], atol=1e-5
        )
        assert torch.allclose(
            s1_b["lane_probs"][:, 1], s1_a["lane_probs"][:, 1, [2, 1, 0]], atol=1e-5
        )
        assert torch.allclose(
            s1_b["lane_probs"][:, 2], s1_a["lane_probs"][:, 0, [2, 1, 0]], atol=1e-5
        )

    # Check Stage-1 freeze isolation during a Phase-2 optimizer step
    model.set_stage1_frozen(True)
    for mod in model.encoder._stage1_submodules():
        assert mod.training is False
        for param in mod.parameters():
            assert param.requires_grad is False
    for param in model.encoder.stage1_parameters():
        assert param.requires_grad is False

    with torch.no_grad():
        s1_before = {
            k: v.clone() for k, v in model.forward_stage1(hero_a[:, :10], rad_a, pos_a).items()
        }

    model.train(True)
    for mod in model.encoder._stage1_submodules():
        assert mod.training is False

    rows = [
        _make_training_row(
            match_id=99000 + i,
            start_datetime=1794650000 + i * 60,
            radiant_win=(i % 2 == 0),
        )
        for i in range(16)
    ]
    ds = DotaDraftDataset(rows, vidx, max_item_len=8)
    batch = next(iter(TensorBatchLoader(ds, batch_size=8, shuffle=False)))
    opt2 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    opt2.zero_grad()
    out2 = model(
        batch["hero_idx"],
        batch["is_radiant"],
        batch["pos_idx"],
        batch["item_input_ids"],
    )
    loss2, _ = compute_multitask_loss(out2, batch, cfg, stage_mode="stage2")
    loss2.backward()
    assert model.encoder.hero_emb.weight.grad is None
    assert model.encoder.s2_hero_emb.weight.grad is not None
    assert model.encoder.stage2_layers[0].norm1.weight.grad is not None
    assert model.encoder.combat_rate_head[-1].bias.grad is not None
    assert float(model.encoder.combat_rate_head[-1].bias.grad[3].abs().item()) > 0.0
    assert model.item_decoder.minute_head[-1].bias.grad is not None
    opt2.step()

    model.eval()
    with torch.no_grad():
        s1_after = model.forward_stage1(hero_a[:, :10], rad_a, pos_a)
    for k in ("win_logit", "duration_quantiles", "lane_logits", "lead10", "slot_memory"):
        assert torch.allclose(s1_before[k], s1_after[k], atol=1e-6)

    # Full two-phase train + interrupt at epoch 2 + resume to epoch 4 + ONNX export/parity
    train_rows, val_rows = split_rows_train_val(rows, val_split=0.25, seed=42)
    cfg_interrupt = copy.deepcopy(cfg)
    cfg_interrupt.epochs = 2
    cfg_interrupt.stage1_epochs = 2
    res_p1 = train_from_rows(train_rows, val_rows, sample_vocab, cfg_interrupt)
    assert res_p1["history"][-1]["phase"] == 1
    assert (cfg.checkpoint_dir / "best_stage1.pt").exists()

    # Phase 2 continuation via full cfg (epochs=4, stage1_epochs=2)
    train_ds = DotaDraftDataset(train_rows, vidx, max_item_len=8)
    val_ds = DotaDraftDataset(val_rows, vidx, max_item_len=8)
    res_full = train_from_datasets(train_ds, val_ds, sample_vocab, cfg, vidx=vidx)
    assert len(res_full["history"]) == 4
    assert [h["phase"] for h in res_full["history"]] == [1, 1, 2, 2]
    assert compute_stage1_val_score(res_full["history"][1]["val"]) > 0.0
    assert compute_stage2_val_score(res_full["history"][-1]["val"]) > 0.0

    exported = export_to_onnx(res_full["best_checkpoint"], cfg.export_dir)
    assert exported["encoder"].exists()
    parity = verify_onnx_parity(res_full["best_checkpoint"], cfg.export_dir, atol=1e-4)
    assert parity["passed"] is True


def test_fully_masked_branchless_loss_and_diagnostics_bundle(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    vidx = VocabIndex(sample_vocab)
    shard_path = tmp_path / "shard_diag.parquet"
    rows = [
        _make_training_row(
            match_id=9700 + i,
            start_datetime=1763000000 + i * 600,
            radiant_win=(i % 2 == 0),
            is_pro=(i % 4 == 0),
            duration_seconds=1800 + i * 90,
        )
        for i in range(12)
    ]
    tbl = pa.Table.from_pylist(rows, schema=PARQUET_ARROW_SCHEMA)
    pq.write_table(tbl, shard_path, compression="zstd")

    cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        stage1_pair_dim=8,
        max_item_len=8,
        batch_size=6,
        epochs=2,
        stage1_epochs=1,
        val_split=0.25,
        pro_val_min_count=0,
        use_amp=False,
    )
    res = train_from_shards(
        [shard_path],
        sample_vocab,
        cfg,
        manifest={"game_version_id": 190, "game_version_name": "7.41f"},
    )
    assert res["best_epoch"] in (1, 2)
    assert res["best_stage1_epoch"] == 1
    assert res["dataset_summary"]["num_total"] == 12
    assert res["dataset_summary"]["num_val"] == 3
    assert res["val_ds"] is not None

    exported = export_to_onnx(res["best_checkpoint"], cfg.export_dir)
    parity = verify_onnx_parity(res["best_checkpoint"], cfg.export_dir, atol=1e-4)
    assert parity["passed"] is True

    # Branchless loss & metric tensors must match float outputs and keep grads finite on all-masked batch
    model = D2OracleModel(res["spec"], vidx.build_skill_mask())
    raw_b = next(iter(TensorBatchLoader(res["val_ds"], batch_size=3, shuffle=False)))
    masked_b = {k: v.clone() for k, v in raw_b.items()}
    masked_b["lane_targets"].fill_(IGNORE_INDEX)
    masked_b["lead10_mask"].zero_()
    masked_b["combat_rate_mask"].zero_()
    masked_b["combat_share_mask"].zero_()
    masked_b["econ_kda_mask"].zero_()
    masked_b["item_target_ids"].fill_(PAD_ITEM_ID)
    masked_b["item_time_mask"].zero_()
    masked_b["skill_targets"].fill_(IGNORE_INDEX)
    masked_b["talent_targets"].fill_(IGNORE_INDEX)
    masked_b["is_pro_meta"].zero_()

    out = model(
        masked_b["hero_idx"],
        masked_b["is_radiant"],
        masked_b["pos_idx"],
        masked_b["item_input_ids"],
    )
    loss_f, sc_f = compute_multitask_loss(out, masked_b, cfg, stage_mode="all")
    loss_t, sc_t = compute_multitask_loss_tensors(out, masked_b, cfg, stage_mode="all")
    assert float(loss_f.item()) == pytest.approx(float(loss_t.item()), abs=1e-6)
    for k in sc_f:
        assert sc_f[k] == pytest.approx(float(sc_t[k].item()), abs=1e-6)
    loss_t.backward()
    assert torch.isfinite(loss_t)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    bm = compute_batch_metrics(out, masked_b)
    assert "pro_win_acc" not in bm
    assert bm["lane_acc"] == (0.0, 0)

    # Full validation diagnostics + sample comparison + report packaging
    diag = collect_validation_diagnostics(
        res["best_checkpoint"],
        res["val_ds"],
        vidx,
        cfg,
        max_eval_matches=10,
        max_decode_matches=3,
    )
    assert diag["num_evaluated"] == 3
    assert diag["win_calibration"]["count"] == 3
    lane_diag = diag["stage1_breakdown"]["lanes"]
    assert lane_diag["logloss"] is not None and lane_diag["logloss"] > 0.0
    assert lane_diag["brier"] is not None and 0.0 <= lane_diag["brier"] <= 2.0
    assert lane_diag["mean_pred_prob"] is not None
    assert sum(lane_diag["mean_pred_prob"].values()) == pytest.approx(1.0, abs=1e-3)
    assert "P1" in diag["per_position"] and "combat_share_mae" in diag["per_position"]["P1"]
    assert diag["duration_override_check"]["stage1_win_max_diff"] < 1e-5
    assert diag["item_decode_stats"]["num_decoded_matches"] == 3

    sample_txt = format_sample_comparison(
        res["sample_match"], vidx, sample_vocab, cfg, cfg.export_dir
    )
    assert "True Lanes:" in sample_txt
    assert "Pred(auto):" in sample_txt
    assert "True      :" in sample_txt

    report_dir = tmp_path / "report"
    written = write_training_report(
        report_dir,
        train_result=res,
        cfg=cfg,
        vocab=sample_vocab,
        exported=exported,
        parity=parity,
        diagnostics=diag,
        sample_comparison=sample_txt,
    )
    assert written["summary_md"].exists()
    assert written["training_summary"].exists()
    assert written["history"].exists()

    mc_written = json.loads(exported["model_config"].read_text(encoding="utf-8"))
    assert mc_written["model_summary"]["total_matches"] == 12
    assert mc_written["model_summary"]["val_matches"] == 3
    assert mc_written["model_summary"]["num_heroes"] == sample_vocab["heroes"]["num_heroes"]
    assert mc_written["model_summary"]["num_key_items"] == sample_vocab["items"]["num_key_items"]
    assert mc_written["model_summary"]["bundle_size_mb"] is not None

    archive_path = package_export_bundle(tmp_path / "d2oracle_exports", cfg.export_dir, report_dir)
    assert archive_path.exists()
    with zipfile.ZipFile(archive_path) as zf:
        names = set(zf.namelist())
        assert "d2oracle_encoder.onnx" in names
        assert "d2oracle_item_decoder.onnx" in names
        assert "model_config.json" in names
        assert "vocab.json" in names
        assert "report/history.json" in names
        assert "report/training_config.json" in names
        assert "report/training_summary.json" in names
        assert "report/summary.md" in names
        assert "report/sample_predictions.txt" in names
    assert sorted(p.name for p in cfg.export_dir.iterdir()) == [
        "d2oracle_encoder.onnx",
        "d2oracle_item_decoder.onnx",
        "model_config.json",
        "vocab.json",
    ]


def test_v4_ordinal_lane5_targets_and_skill_rank_penalty(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    vidx = VocabIndex(sample_vocab)
    rows = []
    outcomes = ("RADIANT_STOMP", "RADIANT_VICTORY", "TIE", "DIRE_VICTORY", "DIRE_STOMP")
    for i in range(5):
        r = _make_training_row(match_id=98000 + i, start_datetime=1794700000 + i * 60)
        r["top_lane_outcome"] = outcomes[i]
        r["mid_lane_outcome"] = outcomes[(i + 1) % 5]
        r["bottom_lane_outcome"] = outcomes[(i + 2) % 5]
        # Give all 10 heroes 10 skill upgrades across levels 1..10 so cumulative slot-0 spam violates the rank-4 cap strongly.
        r["ability_learn_ids"] = [
            (
                [5003, 5004, 5003, 5004, 5003, 5006, 5003, 5004, 5004, 7314]
                if hid == 1
                else [1659, 1660, 1659, 1660, 1659, 1662, 1659, 1660, 1660, 1661]
            )
            for hid in r["hero_ids"]
        ]
        r["ability_learn_levels"] = [list(range(1, 11)) for _ in r["hero_ids"]]
        r["ability_learn_times"] = [list(range(60, 10 * 60 + 1, 60)) for _ in r["hero_ids"]]
        r["ability_learn_ranks"] = [[1] * 10 for _ in r["hero_ids"]]
        r["ability_learn_is_talent"] = [[False] * 10 for _ in r["hero_ids"]]
        rows.append(r)

    ds = DotaDraftDataset(rows, vidx, max_item_len=8)
    assert ds._tensors["lane5_targets"][0].tolist() == [0, 1, 2]
    assert ds._tensors["lane5_targets"][3].tolist() == [3, 4, 0]

    cfg_no_pen = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        w_skill_rank_penalty=0.0,
        use_amp=False,
    )
    cfg_with_pen = copy.deepcopy(cfg_no_pen)
    cfg_with_pen.w_skill_rank_penalty = 0.2

    batch = next(iter(TensorBatchLoader(ds, batch_size=5, shuffle=False)))
    spec = build_model_spec(vidx, cfg_with_pen)
    model = D2OracleModel(spec, vidx.build_skill_mask())
    model.eval()
    with torch.no_grad():
        out = model(
            batch["hero_idx"],
            batch["is_radiant"],
            batch["pos_idx"],
            batch["item_input_ids"],
        )
        # Force skill logits to strongly violate cumulative rank caps by spamming skill slot 0 on every level
        violating = {k: v.clone() for k, v in out.items()}
        violating["skill_logits"] = torch.full_like(out["skill_logits"], -20.0)
        violating["skill_logits"][:, :, :, 0] = 20.0

    _, sc_base = compute_multitask_loss(violating, batch, cfg_no_pen, stage_mode="all")
    _, sc_pen = compute_multitask_loss(violating, batch, cfg_with_pen, stage_mode="all")
    assert sc_pen["loss_skill"] > sc_base["loss_skill"] + 1.0


def test_v4_stage1_early_stop_temperature_cal_and_loader_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_vocab: dict[str, Any]
) -> None:
    vidx = VocabIndex(sample_vocab)
    rows = [
        _make_training_row(
            match_id=99500 + i,
            start_datetime=1794710000 + i * 60,
            radiant_win=(i % 2 == 0),
        )
        for i in range(96)
    ]
    ds = DotaDraftDataset(rows, vidx, max_item_len=8)
    s1_loader = TensorBatchLoader(ds, batch_size=32, shuffle=False, keys=STAGE1_BATCH_KEYS)
    first_b = next(iter(s1_loader))
    assert set(first_b.keys()) == set(STAGE1_BATCH_KEYS)
    assert "item_input_ids" not in first_b

    cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt_cal",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "exp_cal",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        batch_size=32,
        epochs=2,
        two_phase=False,
        fit_win_temperature=True,
        use_amp=False,
        resume=False,
    )
    spec = build_model_spec(vidx, cfg)
    model = D2OracleModel(spec, vidx.build_skill_mask())
    # Force strong overconfident logits (+4.0) against 50/50 targets -> optimal calibration T > 1.5
    with torch.no_grad():
        model.encoder.rad_win_bias.fill_(4.0)
        model.encoder.win_temperature.fill_(1.0)

    fitted_t = fit_win_temperature(model, s1_loader, torch.device("cpu"), min_samples=64)
    assert fitted_t > 1.5
    assert float(model.encoder.win_temperature.item()) == pytest.approx(fitted_t, abs=1e-6)

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cfg.checkpoint_dir / "cal_ckpt.pt"
    (cfg.checkpoint_dir / "vocab.json").write_text(json.dumps(sample_vocab), encoding="utf-8")
    torch.save(
        {"epoch": 1, "spec": spec.to_dict(), "model_state_dict": model.state_dict()}, ckpt_path
    )
    export_to_onnx(ckpt_path, cfg.export_dir)
    parity = verify_onnx_parity(ckpt_path, cfg.export_dir, atol=1e-4)
    assert parity["passed"] is True

    for k_i16 in ("hero_idx", "item_input_ids", "item_target_ids"):
        assert ds._tensors[k_i16].dtype == torch.int16
    for k_i8 in (
        "is_radiant",
        "pos_idx",
        "lane_targets",
        "lane5_targets",
        "skill_targets",
        "talent_targets",
    ):
        assert ds._tensors[k_i8].dtype == torch.int8
    for k_bool in (
        "lead10_mask",
        "combat_rate_mask",
        "combat_share_mask",
        "econ_kda_mask",
        "item_time_mask",
    ):
        assert ds._tensors[k_bool].dtype == torch.bool
    assert ds[0]["hero_idx"].dtype == torch.long
    assert ds[0]["skill_targets"].dtype == torch.long

    # Deterministically verify Phase-1 early stopping triggers strictly before stage1_epochs
    import training.train as train_mod

    s1_calls = 0

    def _worsening_s1(_metrics: dict[str, float]) -> float:
        nonlocal s1_calls
        s1_calls += 1
        return float(s1_calls)

    monkeypatch.setattr(train_mod, "compute_stage1_val_score", _worsening_s1)

    cfg_es = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt_es",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "exp_es",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        batch_size=32,
        epochs=10,
        two_phase=True,
        stage1_epochs=8,
        stage1_patience=2,
        stage2_patience=0,
        fit_win_temperature=True,
        lr=1e-2,
        use_amp=False,
        resume=False,
    )
    train_rows, val_rows = split_rows_train_val(rows, val_split=0.2, seed=42)
    res_es = train_from_rows(train_rows, val_rows, sample_vocab, cfg_es)
    p1_epochs = [h["epoch"] for h in res_es["history"] if h["phase"] == 1]
    p2_epochs = [h["epoch"] for h in res_es["history"] if h["phase"] == 2]
    assert p1_epochs == [1, 2, 3]
    assert len(p1_epochs) < (cfg_es.stage1_epochs or 0)
    assert p2_epochs == list(range(4, 11))
    assert [h["epoch"] for h in res_es["history"]] == list(range(1, 11))
    assert res_es["history"][-1]["phase"] == 2

    # Deterministically verify Phase-2 early stopping (stage2_patience) halts strictly before cfg.epochs
    s2_calls = 0

    def _worsening_s2(_metrics: dict[str, float]) -> float:
        nonlocal s2_calls
        s2_calls += 1
        return float(s2_calls)

    monkeypatch.setattr(train_mod, "compute_stage2_val_score", _worsening_s2)

    cfg_s2es = copy.deepcopy(cfg_es)
    cfg_s2es.checkpoint_dir = tmp_path / "ckpt_s2es"
    cfg_s2es.stage1_epochs = 2
    cfg_s2es.stage1_patience = 0
    cfg_s2es.epochs = 12
    cfg_s2es.stage2_patience = 2
    res_s2es = train_from_rows(train_rows, val_rows, sample_vocab, cfg_s2es)
    assert [h["phase"] for h in res_s2es["history"]] == [1, 1, 2, 2, 2, 2, 2]
    assert len(res_s2es["history"]) < cfg_s2es.epochs


def test_adaptive_schedule_and_improved_loss_terms(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    base_cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt_adapt",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export",
        batch_size=512,
        epochs=20,
        stage1_epochs=10,
        fm_l2_weight=3e-3,
        auto_schedule=True,
        target_stage2_steps=14000,
    )
    small_cfg = resolve_adaptive_training_schedule(58_500, base_cfg)
    assert small_cfg.batch_size == 256
    assert 8 <= (small_cfg.stage1_epochs or 0) <= 10
    assert small_cfg.epochs == (small_cfg.stage1_epochs or 0) + 28
    assert small_cfg.fm_l2_weight > base_cfg.fm_l2_weight

    mid_cfg = resolve_adaptive_training_schedule(126_000, base_cfg)
    assert mid_cfg.batch_size == 256
    assert 8 <= (mid_cfg.stage1_epochs or 0) <= 10
    assert 24 <= (mid_cfg.epochs - (mid_cfg.stage1_epochs or 0)) <= 28

    large_cfg = resolve_adaptive_training_schedule(400_000, base_cfg)
    assert large_cfg.batch_size == 512
    assert large_cfg.epochs < small_cfg.epochs
    assert large_cfg.fm_l2_weight == pytest.approx(base_cfg.fm_l2_weight, abs=1e-7)

    vidx = VocabIndex(sample_vocab)
    rows = [
        _make_training_row(match_id=850000 + i, start_datetime=1795000000 + i, radiant_win=True)
        for i in range(2)
    ]
    ds = DotaDraftDataset(rows, vidx, max_item_len=8)
    batch = {k: torch.stack([ds[0][k], ds[1][k]], dim=0) for k in ds[0]}
    spec = build_model_spec(
        vidx,
        TrainingConfig(
            d_model=32,
            nhead=4,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=64,
            max_item_len=8,
        ),
    )
    model = D2OracleModel(spec, vidx.build_skill_mask())
    model.eval()
    with torch.no_grad():
        base_out = model(
            batch["hero_idx"],
            batch["is_radiant"],
            batch["pos_idx"],
            batch["item_input_ids"],
        )

    # 1. Ordinal EMD term in loss_lanes must penalize extreme misclassifications > adjacent tie
    batch_lane = {k: v.clone() for k, v in batch.items()}
    batch_lane["lane_targets"].fill_(0)  # Radiant
    batch_lane["lane5_targets"].fill_(1)  # RadWin (ordinal idx 1)

    out_adj = {k: v.clone() for k, v in base_out.items()}
    out_adj["lane_logits5"] = torch.full_like(base_out["lane_logits5"], -10.0)
    out_adj["lane_logits5"][..., 2] = 10.0  # Tie (distance 1 from RadWin)
    p_adj = torch.softmax(out_adj["lane_logits5"], dim=-1)
    out_adj["lane_probs"] = torch.stack(
        [p_adj[..., 0] + p_adj[..., 1], p_adj[..., 2], p_adj[..., 3] + p_adj[..., 4]], dim=-1
    )
    out_adj["lane_logits"] = torch.log(out_adj["lane_probs"].clamp(min=1e-7))

    out_far = {k: v.clone() for k, v in base_out.items()}
    out_far["lane_logits5"] = torch.full_like(base_out["lane_logits5"], -10.0)
    out_far["lane_logits5"][..., 4] = 10.0  # DireStomp (distance 3 from RadWin)
    p_far = torch.softmax(out_far["lane_logits5"], dim=-1)
    out_far["lane_probs"] = torch.stack(
        [p_far[..., 0] + p_far[..., 1], p_far[..., 2], p_far[..., 3] + p_far[..., 4]], dim=-1
    )
    out_far["lane_logits"] = torch.log(out_far["lane_probs"].clamp(min=1e-7))

    cfg_emd = TrainingConfig(max_item_len=8, lane_emd_weight=0.25)
    _, sc_adj = compute_multitask_loss(out_adj, batch_lane, cfg_emd, stage_mode="stage1")
    _, sc_far = compute_multitask_loss(out_far, batch_lane, cfg_emd, stage_mode="stage1")
    assert sc_far["loss_lanes"] > sc_adj["loss_lanes"] + 0.05

    # 2. Monotonic item timing penalty + label smoothing
    out_mono = {k: v.clone() for k, v in base_out.items()}
    out_rev = {k: v.clone() for k, v in base_out.items()}
    # Match target item times monotonically increasing, test mono vs non-mono predictions at steps 0 & 1
    out_mono["item_minutes"][..., 0, :] = 8.0
    out_mono["item_minutes"][..., 1, :] = 18.0
    out_rev["item_minutes"][..., 0, :] = 18.0
    out_rev["item_minutes"][..., 1, :] = 8.0
    batch_item = {k: v.clone() for k, v in batch.items()}
    batch_item["item_target_minutes"][:, :, 0] = 13.0
    batch_item["item_target_minutes"][:, :, 1] = 13.0
    batch_item["item_time_mask"].zero_()
    batch_item["item_time_mask"][:, :, :2] = 1.0

    cfg_item = TrainingConfig(max_item_len=8, item_time_mono_weight=0.20, item_label_smoothing=0.05)
    cfg_no_item = TrainingConfig(
        max_item_len=8, item_time_mono_weight=0.0, item_label_smoothing=0.0
    )
    _, sc_mono = compute_multitask_loss(out_mono, batch_item, cfg_item, stage_mode="stage2")
    _, sc_rev = compute_multitask_loss(out_rev, batch_item, cfg_item, stage_mode="stage2")
    _, sc_plain = compute_multitask_loss(out_mono, batch_item, cfg_no_item, stage_mode="stage2")
    assert sc_rev["loss_item_time"] > sc_mono["loss_item_time"] + 0.3
    assert sc_mono["loss_item_ce"] != pytest.approx(sc_plain["loss_item_ce"], abs=1e-4)


def test_bilinear_fm_active_batch_l2_learns_pairwise_signal_and_win_res_detach(
    sample_vocab: dict[str, Any],
) -> None:
    torch.manual_seed(42)
    # Build synthetic 16-hero vocab so unique 10-hero drafts can carry pure synergy/counter signal
    vocab = copy.deepcopy(sample_vocab)
    base_hero = copy.deepcopy(vocab["heroes"]["by_id"]["1"])
    vocab["heroes"]["num_heroes"] = 16
    vocab["heroes"]["id_to_idx"] = {str(i): i for i in range(1, 17)}
    vocab["heroes"]["idx_to_id"] = [None, *list(range(1, 17))]
    vocab["heroes"]["by_id"] = {}
    for hid in range(1, 17):
        hm = copy.deepcopy(base_hero)
        hm["id"] = hid
        hm["idx"] = hid
        hm["short_name"] = f"hero_{hid}"
        hm["display_name"] = f"Hero {hid}"
        vocab["heroes"]["by_id"][str(hid)] = hm

    vidx = VocabIndex(vocab)
    cfg = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        stage1_pair_dim=16,
        stage1_pair_dropout=0.0,
        stage1_win_trunk_scale=0.50,
        fm_l2_weight=3e-3,
        fm_pair_l2_scale=0.25,
    )
    spec = build_model_spec(vidx, cfg)
    enc = D2OracleEncoder(
        spec, vidx.build_skill_mask(), skill_rank_caps=vidx.build_skill_rank_caps()
    )

    # 1. Active-batch L2 must give strictly ZERO gradient on heroes absent from the batch
    enc.zero_grad(set_to_none=True)
    sub_h = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
    sub_p = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]], dtype=torch.long)
    l2_val = enc.fm_l2(sub_h, sub_p, pair_l2_scale=cfg.fm_pair_l2_scale)
    l2_val.backward()
    assert enc.fm_syn is not None and enc.fm_cnt_a is not None and enc.fm_cnt_b is not None
    assert enc.fm_syn.weight.grad is not None
    assert float(enc.fm_syn.weight.grad[11:].abs().max().item()) == 0.0
    assert float(enc.fm_cnt_a.weight.grad[11:].abs().max().item()) == 0.0
    assert float(enc.fm_syn.weight.grad[1:11].abs().max().item()) > 0.0

    # 2. win_res_mlp must completely detach cls_out, rad_pool, dire_pool -> zero Stage-1 backbone grad
    enc.zero_grad(set_to_none=True)
    with torch.no_grad():
        assert enc.win_res_mlp is not None
        torch.nn.init.normal_(enc.win_res_mlp[-1].weight, std=0.2)
    rad = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.long)
    s1 = enc.forward_stage1(sub_h, rad, sub_p)
    s1["win_logit"].sum().backward()
    assert enc.cls_token.grad is None or float(enc.cls_token.grad.abs().max().item()) == 0.0
    assert (
        enc.hero_emb.weight.grad is None
        or float(enc.hero_emb.weight.grad.abs().max().item()) == 0.0
    )
    assert enc.layers[0].norm1.weight.grad is None

    # 3. Synthetic pure pairwise synergy (1+2) and counter (3 vs 4) signal: active-batch L2 must NOT collapse FM
    rng = torch.Generator().manual_seed(7)
    n_samples = 512
    heroes_list = []
    y_list = []
    for _ in range(n_samples):
        perm = torch.randperm(16, generator=rng)[:10] + 1
        rad_set = set(perm[:5].tolist())
        dire_set = set(perm[5:].tolist())
        score = 0.0
        if 1 in rad_set and 2 in rad_set:
            score += 3.0
        if 1 in dire_set and 2 in dire_set:
            score -= 3.0
        if 3 in rad_set and 4 in dire_set:
            score += 3.0
        if 3 in dire_set and 4 in rad_set:
            score -= 3.0
        heroes_list.append(perm)
        y_list.append(
            1.0 if score > 0 else (0.0 if score < 0 else float(torch.rand((), generator=rng) > 0.5))
        )

    all_h = torch.stack(heroes_list, dim=0)
    all_r = rad.expand(n_samples, 10)
    all_p = sub_p.expand(n_samples, 10)
    all_y = torch.tensor(y_list, dtype=torch.float32)

    opt = torch.optim.Adam(enc.fm_parameters(), lr=2e-2)
    enc.train()
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        logits = enc.compute_fm_win_logit(all_h, all_r, all_p).squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, all_y)
        loss = loss + cfg.fm_l2_weight * enc.fm_l2(all_h, all_p, pair_l2_scale=cfg.fm_pair_l2_scale)
        loss.backward()
        opt.step()

    enc.eval()
    decomp = enc.decompose_win_logit(all_h, all_r, all_p)
    assert float(decomp["fm_syn"].std().item()) > 0.15
    assert float(decomp["fm_cnt"].std().item()) > 0.15
    # Verify synergy pair (1,2) on Radiant beats (1,2) split across teams
    syn_together = torch.tensor([[1, 2, 5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.long)
    syn_split = torch.tensor([[1, 8, 5, 6, 7, 2, 9, 10, 11, 12]], dtype=torch.long)
    assert (
        float(enc.compute_fm_win_logit(syn_together, rad, sub_p).item())
        > float(enc.compute_fm_win_logit(syn_split, rad, sub_p).item()) + 0.5
    )


def test_stage2_exact_side_equivariance_mirror_augmentation_and_partial_draft(
    sample_vocab: dict[str, Any],
) -> None:
    torch.manual_seed(11)
    vidx = VocabIndex(sample_vocab)
    cfg = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=2,
        stage2_num_layers=2,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_item_len=8,
    )
    spec = build_model_spec(vidx, cfg)
    model = D2OracleModel(
        spec, vidx.build_skill_mask(), skill_rank_caps=vidx.build_skill_rank_caps()
    )
    assert not hasattr(model.encoder, "s2_team_emb")
    with torch.no_grad():
        # Activate Stage-2 relative attention biases & FM weights to verify full non-trivial equivariance
        torch.nn.init.normal_(model.encoder.s2_same_team_bias, std=0.3)
        torch.nn.init.normal_(model.encoder.s2_opp_team_bias, std=0.3)
        torch.nn.init.normal_(model.encoder.s2_self_bias, std=0.3)
        torch.nn.init.normal_(model.encoder.fm_h_bias.weight, std=0.3)
        torch.nn.init.normal_(model.encoder.fm_hp_bias.weight, std=0.3)
        model.encoder.rad_win_bias.zero_()
    model.eval()

    hero_a = torch.tensor([[1, 2, 1, 2, 1, 2, 2, 1, 1, 2]], dtype=torch.long)
    rad = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.long)
    pos_a = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]], dtype=torch.long)
    hero_b = torch.cat([hero_a[:, 5:], hero_a[:, :5]], dim=1)
    pos_b = torch.cat([pos_a[:, 5:], pos_a[:, :5]], dim=1)
    items_a = torch.full((1, 10, 4), BOS_ITEM_ID, dtype=torch.long)
    items_a[:, :5, 1] = 3
    items_a[:, 5:, 1] = 4
    items_b = torch.cat([items_a[:, 5:], items_a[:, :5]], dim=1)

    with torch.no_grad():
        out_a = model(hero_a, rad, pos_a, items_a)
        out_b = model(hero_b, rad, pos_b, items_b)

    for key in (
        "combat_rates",
        "econ_kda_quantiles",
        "skill_logits",
        "talent_logits",
        "slot_memory",
        "item_logits",
        "item_minutes",
    ):
        swapped_a = torch.cat([out_a[key][:, 5:], out_a[key][:, :5]], dim=1)
        assert torch.allclose(out_b[key], swapped_a, atol=1e-4), (
            f"Stage-2 side equivariance failed on {key}"
        )
    swapped_shares = torch.cat(
        [out_a["combat_shares"][:, 1:2], out_a["combat_shares"][:, 0:1]], dim=1
    )
    assert torch.allclose(out_b["combat_shares"], swapped_shares, atol=1e-5)

    # Verify mirror_batch_radiant_dire flips every side-relative target accurately
    row = _make_training_row(
        match_id=99801,
        start_datetime=1794750000,
        radiant_win=True,
        top_lane_outcome="RADIANT_STOMP",
        mid_lane_outcome="TIE",
        bottom_lane_outcome=None,
        gold_lead_10m=1200,
        xp_lead_10m=-500,
    )
    ds = DotaDraftDataset([row, row], vidx, max_item_len=8)
    batch = next(iter(TensorBatchLoader(ds, batch_size=2, shuffle=False)))
    mirrored = mirror_batch_radiant_dire(batch, flip_mask=torch.tensor([True, False]))

    assert torch.equal(mirrored["hero_idx"][0, :5], batch["hero_idx"][0, 5:])
    assert torch.equal(mirrored["hero_idx"][0, 5:], batch["hero_idx"][0, :5])
    assert torch.equal(mirrored["is_radiant"][0], batch["is_radiant"][0])
    assert float(mirrored["radiant_win"][0].item()) == 0.0
    assert float(mirrored["radiant_win"][1].item()) == 1.0
    # Top=RAD_STOMP(0/0), Mid=TIE(1/2), Bot=IGNORE -> swapped Top=IGNORE, Mid=TIE(1/2), Bot=DIRE_STOMP(2/4)
    assert mirrored["lane_targets"][0].tolist() == [IGNORE_INDEX, 1, 2]
    assert mirrored["lane5_targets"][0].tolist() == [IGNORE_INDEX, 2, 4]
    assert torch.allclose(mirrored["lead10_targets"][0], -batch["lead10_targets"][0])
    assert torch.equal(mirrored["combat_shares"][0, 0], batch["combat_shares"][0, 1])
    assert torch.equal(mirrored["combat_shares"][0, 1], batch["combat_shares"][0, 0])
    assert torch.equal(mirrored["skill_targets"][0, :5], batch["skill_targets"][0, 5:])
    assert torch.equal(mirrored["item_target_ids"][0, :5], batch["item_target_ids"][0, 5:])
    # Unflipped sample 1 must remain identical
    assert torch.equal(mirrored["hero_idx"][1], batch["hero_idx"][1])
    assert torch.equal(mirrored["lane_targets"][1], batch["lane_targets"][1])

    # Partial-draft cleanliness: empty slots zeroed in slot_memory and masked out of combat_shares
    part_h = torch.tensor([[1, 2, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
    with torch.no_grad():
        part_out = model(part_h, rad, pos_a, items_a)
    assert torch.allclose(
        part_out["slot_memory"][0, 2:], torch.zeros_like(part_out["slot_memory"][0, 2:]), atol=1e-6
    )
    assert float(part_out["combat_shares"][0, 0, 2:, :].max().item()) < 1e-3
    assert torch.allclose(
        part_out["combat_shares"][0, 0, :2, :].sum(dim=0), torch.ones(4), atol=1e-4
    )
    assert (
        torch.isfinite(part_out["item_logits"]).all()
        and torch.isfinite(part_out["item_minutes"]).all()
    )


def test_skill_rank_penalty_enforces_hero_specific_ultimate_caps(
    sample_vocab: dict[str, Any],
) -> None:
    vocab = copy.deepcopy(sample_vocab)
    vocab["abilities"]["by_id"]["5006"]["is_ultimate"] = True
    # Add Meepo (82) to verify custom Meepo ultimate cap [0] + [1]*8 + [2]*7 + [3]*2
    meepo_idx = int(vocab["heroes"]["num_heroes"]) + 1
    vocab["heroes"]["num_heroes"] = meepo_idx
    vocab["heroes"]["id_to_idx"]["82"] = meepo_idx
    vocab["heroes"]["idx_to_id"].append(82)
    vocab["heroes"]["by_id"]["82"] = {
        "idx": meepo_idx,
        "id": 82,
        "short_name": "meepo",
        "display_name": "Meepo",
        "primary_attr": "agi",
        "attack_type": "Melee",
        "roles": ["Carry"],
        "skill_ability_ids": [5426, 5427, 5428, 5429],
        "talent_tiers": {"10": [], "15": [], "20": [], "25": []},
        "img": None,
        "icon": None,
    }
    for sid, nm, ult in (
        (5426, "meepo_earthbind", False),
        (5427, "meepo_poof", False),
        (5428, "meepo_ransack", False),
        (5429, "meepo_divided_we_stand", True),
    ):
        vocab["abilities"]["by_id"][str(sid)] = {
            "id": sid,
            "name": nm,
            "display_name": nm,
            "is_talent": False,
            "is_innate": False,
            "is_levelable": True,
            "is_ultimate": ult,
            "img": None,
        }

    vidx = VocabIndex(vocab)
    caps = vidx.build_skill_rank_caps()
    am_idx = vidx.hero_id_to_idx[1]
    assert caps[am_idx, :, 3].tolist() == [0.0] * 5 + [1.0] * 6 + [2.0] * 6 + [3.0]
    assert caps[meepo_idx, :, 3].tolist() == [0.0] + [1.0] * 8 + [2.0] * 7 + [3.0] * 2

    row = _make_training_row(match_id=99820, start_datetime=1794760000)
    row["hero_ids"] = [1] * 10
    # Legal AM build across levels 1..7 (ult taken once at lvl 6, basic skill at lvl 7)
    row["ability_learn_ids"] = [[5003, 5004, 5003, 5004, 5003, 5006, 7314] for _ in range(10)]
    row["ability_learn_levels"] = [[1, 2, 3, 4, 5, 6, 7] for _ in range(10)]
    row["ability_learn_times"] = [[60 * k for k in range(1, 8)] for _ in range(10)]
    row["ability_learn_ranks"] = [[1] * 7 for _ in range(10)]
    row["ability_learn_is_talent"] = [[False] * 7 for _ in range(10)]

    ds = DotaDraftDataset([row], vidx, max_item_len=8)
    batch = next(iter(TensorBatchLoader(ds, batch_size=1, shuffle=False)))

    cfg_no_pen = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        w_skill_rank_penalty=0.0,
    )
    cfg_pen = copy.deepcopy(cfg_no_pen)
    cfg_pen.w_skill_rank_penalty = 1.0

    spec = build_model_spec(vidx, cfg_pen)
    model = D2OracleModel(spec, vidx.build_skill_mask(), skill_rank_caps=caps)
    model.eval()
    with torch.no_grad():
        base_out = model(
            batch["hero_idx"], batch["is_radiant"], batch["pos_idx"], batch["item_input_ids"]
        )

    # Force illegal rank-2 ultimate at level 7 (predict ult at BOTH lvl 6 idx=5 AND lvl 7 idx=6)
    illegal_ult = {k: v.clone() for k, v in base_out.items()}
    illegal_ult["skill_logits"] = torch.full_like(base_out["skill_logits"], -20.0)
    illegal_ult["skill_logits"][:, :, 0, 0] = 20.0
    illegal_ult["skill_logits"][:, :, 1, 1] = 20.0
    illegal_ult["skill_logits"][:, :, 2, 0] = 20.0
    illegal_ult["skill_logits"][:, :, 3, 1] = 20.0
    illegal_ult["skill_logits"][:, :, 4, 0] = 20.0
    illegal_ult["skill_logits"][:, :, 5, 3] = 20.0  # rank 1 ult at lvl 6 (legal)
    illegal_ult["skill_logits"][:, :, 6, 3] = 20.0  # rank 2 ult at lvl 7 (illegal, cap=1)

    _, sc_no_pen = compute_multitask_loss(illegal_ult, batch, cfg_no_pen, stage_mode="stage2")
    _, sc_pen = compute_multitask_loss(illegal_ult, batch, cfg_pen, stage_mode="stage2")
    assert sc_pen["loss_skill"] > sc_no_pen["loss_skill"] + 0.1

    # Whereas legal build (lvl 7 takes basic skill slot 2) incurs ~0 rank penalty
    legal_ult = {k: v.clone() for k, v in illegal_ult.items()}
    legal_ult["skill_logits"][:, :, 6, 3] = -20.0
    legal_ult["skill_logits"][:, :, 6, 2] = 20.0
    _, sc_legal_no = compute_multitask_loss(legal_ult, batch, cfg_no_pen, stage_mode="stage2")
    _, sc_legal_pen = compute_multitask_loss(legal_ult, batch, cfg_pen, stage_mode="stage2")
    assert sc_legal_pen["loss_skill"] == pytest.approx(sc_legal_no["loss_skill"], abs=1e-5)


def test_item_ce_masked_label_smoothing_zero_pad_bos_and_already_bought() -> None:
    vocab_size = 8  # 0=PAD, 1=BOS, 2=EOS, 3..7=real items
    item_in = torch.tensor([[[BOS_ITEM_ID, 3, 5, PAD_ITEM_ID]]], dtype=torch.long)  # [1, 1, 4]
    item_tgt = torch.tensor([[[3, 5, EOS_ITEM_ID, PAD_ITEM_ID]]], dtype=torch.long)

    dist = build_masked_item_target_distribution(
        item_tgt, item_in, vocab_size, label_smoothing=0.10
    )
    assert dist.shape == (1, 1, 4, vocab_size)

    # Zero mass on <PAD> (0) and <BOS> (1) at every step
    assert torch.all(dist[..., PAD_ITEM_ID] == 0.0)
    assert torch.all(dist[..., BOS_ITEM_ID] == 0.0)

    # Step 0 (target=3, nothing bought): smoothing spreads 0.10 strictly over unbought items 3..7 (5 items)
    assert float(dist[0, 0, 0, EOS_ITEM_ID].item()) == 0.0
    assert float(dist[0, 0, 0, 3].item()) == pytest.approx(0.90 + 0.10 / 5.0, abs=1e-6)
    assert float(dist[0, 0, 0, 4].item()) == pytest.approx(0.10 / 5.0, abs=1e-6)
    assert float(dist[0, 0, 0].sum().item()) == pytest.approx(1.0, abs=1e-6)

    # Step 1 (target=5, item 3 already bought in item_in[:, :, 1]): item 3 gets 0.0 smoothing mass
    assert float(dist[0, 0, 1, 3].item()) == 0.0
    assert float(dist[0, 0, 1, EOS_ITEM_ID].item()) == 0.0
    assert float(dist[0, 0, 1, 5].item()) == pytest.approx(0.90 + 0.10 / 4.0, abs=1e-6)
    assert float(dist[0, 0, 1, 4].item()) == pytest.approx(0.10 / 4.0, abs=1e-6)
    assert float(dist[0, 0, 1].sum().item()) == pytest.approx(1.0, abs=1e-6)

    # Step 2 (target=EOS): stays sharp 1.0 on <EOS> (never depressed)
    assert float(dist[0, 0, 2, EOS_ITEM_ID].item()) == pytest.approx(1.0, abs=1e-6)
    assert float(dist[0, 0, 2].sum().item()) == pytest.approx(1.0, abs=1e-6)

    # Step 3 (target=PAD): all zeros
    assert torch.all(dist[0, 0, 3] == 0.0)


def test_recency_weights_eos_by_pos_int8_quantization_and_snapshot_utc(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    # 1. Exponential recency weights: oldest=0.65, newest=1.0, constant=1.0
    w_mono = compute_recency_weights([1000, 1500, 2000], recency_min_weight=0.65)
    assert w_mono[0] == pytest.approx(0.65, abs=1e-5)
    assert w_mono[2] == pytest.approx(1.0, abs=1e-5)
    assert w_mono[0] < w_mono[1] < w_mono[2]

    w_const = compute_recency_weights([1000, 1000, 1000], recency_min_weight=0.65)
    assert w_const.tolist() == [1.0, 1.0, 1.0]

    # Verify streaming vs classic bit-equivalence with recency_min_weight=0.65
    vidx = VocabIndex(sample_vocab)
    rows = [
        _make_training_row(
            match_id=99900 + i,
            start_datetime=1794800000 + i * 3600,
            radiant_win=(i % 2 == 0),
            duration_seconds=1800 + i * 120,
        )
        for i in range(16)
    ]
    shard = tmp_path / "rec_shard.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=PARQUET_ARROW_SCHEMA), shard)
    train_rows, _val_rows = split_rows_train_val(rows, val_split=0.25, seed=42)
    classic_tr = DotaDraftDataset(train_rows, vidx, max_item_len=8, recency_min_weight=0.65)
    bundle = build_streaming_datasets(
        [shard], vidx, val_split=0.25, seed=42, max_item_len=8, recency_min_weight=0.65
    )
    assert torch.allclose(
        bundle.train_ds._tensors["sample_weight"], classic_tr._tensors["sample_weight"], atol=1e-6
    )
    assert float(bundle.train_ds._tensors["sample_weight"].min().item()) == pytest.approx(
        0.65, abs=1e-5
    )
    assert float(bundle.train_ds._tensors["sample_weight"].max().item()) == pytest.approx(
        1.0, abs=1e-5
    )
    assert bundle.val_ds is not None
    assert torch.all(bundle.val_ds._tensors["sample_weight"] == 1.0)

    # 2. Train -> tuned per-position eos_stop_prob_by_pos exported in model_config.json
    cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt_v5",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export_fp32",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        batch_size=6,
        epochs=2,
        stage1_epochs=1,
        val_split=0.25,
        pro_val_min_count=0,
        tune_eos_by_pos=True,
        use_amp=False,
        resume=False,
    )
    manifest = {
        "game_version_id": 190,
        "game_version_name": "7.41f",
        "updated_at": "2026-12-01T12:34:56+00:00",
    }
    res = train_from_shards([shard], sample_vocab, cfg, manifest=manifest)
    assert res["spec"].eos_stop_prob_by_pos is not None
    assert len(res["spec"].eos_stop_prob_by_pos) == 5

    exported_fp32 = export_to_onnx(res["best_checkpoint"], cfg.export_dir, quantize_int8=False)
    mc_fp32 = json.loads(exported_fp32["model_config"].read_text(encoding="utf-8"))
    assert mc_fp32["encoder_arch_version"] == ENCODER_ARCH_VERSION == 6
    assert mc_fp32["model_schema_version"] == MODEL_SCHEMA_VERSION == 2
    assert (
        isinstance(mc_fp32["eos_stop_prob_by_pos"], list)
        and len(mc_fp32["eos_stop_prob_by_pos"]) == 5
    )
    assert isinstance(mc_fp32["eos_stop_prob"], float)
    assert mc_fp32["quantized_int8"] is False

    parity_fp32 = verify_onnx_parity(res["best_checkpoint"], cfg.export_dir, atol=1e-4)
    assert parity_fp32["passed"] is True

    # 3. Optional INT8 dynamic quantization export + parity verification
    int8_dir = tmp_path / "export_int8"
    exported_int8 = export_to_onnx(res["best_checkpoint"], int8_dir, quantize_int8=True)
    mc_int8 = json.loads(exported_int8["model_config"].read_text(encoding="utf-8"))
    assert mc_int8["quantized_int8"] is True
    assert exported_int8["encoder"].stat().st_size < exported_fp32["encoder"].stat().st_size
    parity_int8 = verify_onnx_parity(res["best_checkpoint"], int8_dir)
    assert parity_int8["passed"] is True
    assert parity_int8["quantized_int8"] is True

    # 4. Full-val win_calibration + win_logit_decomposition + dataset_snapshot_utc prefers manifest["updated_at"]
    assert res["val_ds"] is not None
    diag = collect_validation_diagnostics(
        res["best_checkpoint"],
        res["val_ds"],
        vidx,
        cfg,
        max_eval_matches=2,  # Intentionally smaller than len(val_ds)=4 to check full-val Stage 1
        max_decode_matches=2,
    )
    assert diag["win_calibration"]["count"] == len(res["val_ds"]) == 4
    wld = diag["win_logit_decomposition"]
    for key in ("fm_linear_std", "fm_syn_std", "fm_cnt_std", "win_res_std", "corr_linear"):
        assert key in wld

    report_dir = tmp_path / "report_v5"
    written = write_training_report(
        report_dir,
        train_result=res,
        cfg=cfg,
        vocab=sample_vocab,
        manifest=manifest,
        exported=exported_fp32,
        parity=parity_fp32,
        diagnostics=diag,
    )
    summary_md = written["summary_md"].read_text(encoding="utf-8")
    assert "Win logit decomposition:" in summary_md
    mc_updated = json.loads(exported_fp32["model_config"].read_text(encoding="utf-8"))
    assert mc_updated["model_summary"]["dataset_snapshot_utc"] == "2026-12-01T12:34:56+00:00"

    # Fallback to vocab["generated_at"] when manifest lacks updated_at
    fallback_meta = build_model_summary_metadata(
        {"generated_at_utc": "2026-12-05T00:00:00+00:00"},
        {**sample_vocab, "generated_at": "2026-11-15T00:00:00+00:00"},
        manifest={"game_version_id": 190},
    )
    assert fallback_meta["dataset_snapshot_utc"] == "2026-11-15T00:00:00+00:00"


def test_training_dataset_masks_incomplete_stratz_items_and_broken_bex() -> None:
    from collector.validator import validate_and_transform_opendota_match
    from tests.test_opendota_collector import (
        _make_opendota_match,
        _sample_vocab_with_bex_and_742_items,
    )

    vocab = _sample_vocab_with_bex_and_742_items()
    v_idx = VocabIndex(vocab)
    res = validate_and_transform_opendota_match(
        _make_opendota_match(),
        active_gv_id=192,
        active_gv_name="7.42a",
        source="bfs",
        vocab=vocab,
    )
    assert res.valid and res.record is not None
    row = copy.deepcopy(res.record)

    row["key_item_ids"][0] = [50]
    row["key_item_times"][0] = [420]
    row["final_items"][4] = [102, 609, 0, 0, 0, 0, 0]
    row["hero_damage_received"][3] = 0

    ds = DotaDraftDataset([row], v_idx, max_item_len=8)
    sample = ds[0]

    assert (sample["item_target_ids"][0] == PAD_ITEM_ID).all()
    assert float(sample["item_time_mask"][0].sum()) == 0.0
    assert int(sample["item_target_ids"][1, 0]) != PAD_ITEM_ID
    assert float(sample["item_time_mask"][1].sum()) == 2.0
    assert int(sample["item_target_ids"][4, 0]) != PAD_ITEM_ID
    assert float(sample["combat_rate_mask"][3, 2]) == 0.0
    assert float(sample["combat_share_mask"][0, 2]) == 0.0
    assert float(sample["lead10_mask"][0]) == 1.0
    assert float(sample["lead10_mask"][1]) == 0.0


def test_invoker_orb_rank_caps_in_model_and_diagnostics(sample_vocab: dict[str, Any]) -> None:
    vocab = copy.deepcopy(sample_vocab)
    inv_idx = int(vocab["heroes"]["num_heroes"]) + 1
    vocab["heroes"]["num_heroes"] = inv_idx
    vocab["heroes"]["id_to_idx"]["74"] = inv_idx
    vocab["heroes"]["by_id"]["74"] = {
        "idx": inv_idx,
        "name": "invoker",
        "display_name": "Invoker",
        "skill_ability_ids": [5370, 5371, 5372],
        "talent_tiers": {"10": [], "15": [], "20": [], "25": []},
    }
    for sid, nm in ((5370, "invoker_quas"), (5371, "invoker_wex"), (5372, "invoker_exort")):
        vocab["abilities"]["by_id"][str(sid)] = {
            "id": sid,
            "name": nm,
            "display_name": nm,
            "is_talent": False,
            "is_innate": False,
            "is_levelable": True,
            "is_ultimate": False,
            "img": None,
        }

    vidx = VocabIndex(vocab)
    skill_mask = vidx.build_skill_mask()
    expected_caps = vidx.build_skill_rank_caps()
    derived_caps = _derive_skill_rank_caps_from_mask(skill_mask, invoker_idx=inv_idx)
    assert torch.equal(derived_caps[inv_idx], expected_caps[inv_idx])
    assert derived_caps[inv_idx, 0, 0].item() == 1.0
    assert derived_caps[inv_idx, 1, 0].item() == 1.0
    assert derived_caps[inv_idx, 14, 0].item() == 8.0

    # Illegal: Quas picked at both level 1 and level 2 (rank 2 > cap 1 at level 2).
    hero_idx = torch.full((1, 10), 1, dtype=torch.long)
    hero_idx[0, 0] = inv_idx
    skill_targets = torch.full((1, 10, 18), IGNORE_INDEX, dtype=torch.long)
    skill_targets[0, 0, :2] = 0
    logits_bad = torch.full((1, 10, 18, vidx.num_skill_classes), -20.0)
    logits_bad[0, 0, 0, 0] = 20.0
    logits_bad[0, 0, 1, 0] = 20.0
    stats_bad = _skill_legality_stats(logits_bad, skill_targets, hero_idx, vidx, skill_mask)
    assert stats_bad["rank_rule_violation_rate"] == pytest.approx(0.5)

    # Legal: Quas reaches rank 5 at level 9 (cap 5 under min(8, (lvl + 1) // 2)).
    skill_targets_ok = torch.full((1, 10, 18), IGNORE_INDEX, dtype=torch.long)
    skill_targets_ok[0, 0, :9] = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0])
    logits_ok = torch.full((1, 10, 18, vidx.num_skill_classes), -20.0)
    for lvl_i, cls_i in enumerate([0, 1, 0, 1, 0, 1, 0, 1, 0]):
        logits_ok[0, 0, lvl_i, cls_i] = 20.0
    stats_ok = _skill_legality_stats(logits_ok, skill_targets_ok, hero_idx, vidx, skill_mask)
    assert stats_ok["rank_rule_violation_rate"] == 0.0


def test_resume_auto_schedule_and_from_tensors_recency(
    tmp_path: Path, sample_vocab: dict[str, Any]
) -> None:
    vidx = VocabIndex(sample_vocab)
    rows = [
        _make_training_row(match_id=99100 + i, start_datetime=1794800000 + i * 60)
        for i in range(12)
    ]
    train_rows, val_rows = split_rows_train_val(rows, val_split=0.2, seed=42)
    train_ds = DotaDraftDataset(train_rows, vidx, max_item_len=8, recency_min_weight=0.65)
    ds_from_t = DotaDraftDataset.from_tensors(
        train_ds._tensors, vidx, max_item_len=8, recency_min_weight=0.65
    )
    assert ds_from_t.recency_min_weight == pytest.approx(0.65)

    cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt_sched",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        batch_size=4,
        epochs=2,
        two_phase=False,
        auto_schedule=True,
        target_stage2_steps=500,
        fm_l2_weight=3e-3,
        tune_eos_by_pos=False,
        use_amp=False,
        resume=False,
    )
    first_res = train_from_rows(train_rows, val_rows, sample_vocab, cfg)
    sched_cfg = first_res["resolved_config"]
    last_pt = cfg.checkpoint_dir / "last.pt"
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=True)
    assert ckpt["schedule_config"]["epochs"] == sched_cfg.epochs
    assert ckpt["schedule_config"]["batch_size"] == sched_cfg.batch_size
    assert ckpt["schedule_config"]["fm_l2_weight"] == pytest.approx(sched_cfg.fm_l2_weight)

    # Resuming with auto_schedule=True restores the saved schedule instead of unscheduled cfg.
    cfg_resume = copy.deepcopy(cfg)
    cfg_resume.epochs = 2
    cfg_resume.batch_size = 2
    cfg_resume.fm_l2_weight = 1e-1
    cfg_resume.resume = True
    resumed = train_from_rows(train_rows, val_rows, sample_vocab, cfg_resume)
    assert resumed["resolved_config"].epochs == sched_cfg.epochs
    assert resumed["resolved_config"].batch_size == sched_cfg.batch_size
    assert resumed["resolved_config"].fm_l2_weight == pytest.approx(sched_cfg.fm_l2_weight)

    # Legacy checkpoint without schedule_config falls back to resolve_adaptive_training_schedule.
    legacy = torch.load(last_pt, map_location="cpu", weights_only=True)
    legacy.pop("schedule_config")
    torch.save(legacy, last_pt)
    expected_legacy = resolve_adaptive_training_schedule(len(train_rows), cfg_resume)
    resumed_legacy = train_from_rows(train_rows, val_rows, sample_vocab, cfg_resume)
    assert resumed_legacy["resolved_config"].epochs == expected_legacy.epochs
    assert resumed_legacy["resolved_config"].batch_size == expected_legacy.batch_size


def test_model_spec_from_dict_loads_deployed_web_model_config() -> None:
    mc_path = Path("web/public/models/model_config.json")
    if not mc_path.exists():
        pytest.skip("web/public/models/model_config.json not present")
    raw = json.loads(mc_path.read_text(encoding="utf-8"))
    assert "model_summary" in raw
    # Deployed web bundle may lag the active arch version; override arch version to test
    # model_summary stripping and default field serialization cleanly.
    raw_v6 = dict(raw, encoder_arch_version=ENCODER_ARCH_VERSION)
    spec = ModelSpec.from_dict(raw_v6)
    assert spec.model_schema_version == MODEL_SCHEMA_VERSION
    assert spec.encoder_arch_version == ENCODER_ARCH_VERSION
    assert spec.stage1_lane_pair_dim == 12
    assert spec.num_heroes == raw["num_heroes"]
    assert spec.eos_stop_prob_by_pos == raw["eos_stop_prob_by_pos"]


def test_single_pass_eos_tuning_matches_multipass_and_skips_masked_timelines(
    monkeypatch: pytest.MonkeyPatch, sample_vocab: dict[str, Any]
) -> None:
    torch.manual_seed(17)
    vidx = VocabIndex(sample_vocab)
    cfg = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_item_len=8,
    )
    spec = build_model_spec(vidx, cfg)
    model = D2OracleModel(
        spec, vidx.build_skill_mask(), skill_rank_caps=vidx.build_skill_rank_caps()
    )
    model.eval()

    rows = [
        _make_training_row(match_id=99200 + i, start_datetime=1794810000 + i * 60) for i in range(6)
    ]
    # Vary item timeline lengths across positions so candidate thresholds separate cleanly.
    for i, r in enumerate(rows):
        for s in range(10):
            k = (s % 5) + (1 if i % 2 == 0 else 0)
            r["key_item_ids"][s] = [63, 1, 116, 204][:k]
            r["key_item_times"][s] = [420, 780, 1200, 1600][:k]
            r["final_items"][s] = [*r["key_item_ids"][s], *([0] * (6 - len(r["key_item_ids"][s])))]

    ds_clean = DotaDraftDataset(rows, vidx, max_item_len=8)
    # Build a second dataset with 4 extra matches whose item timelines are completely masked (PAD_ITEM_ID).
    ds_mixed_tensors = {
        k: torch.cat([v, v[:4].clone()], dim=0) for k, v in ds_clean._tensors.items()
    }
    ds_mixed_tensors["item_target_ids"][6:] = PAD_ITEM_ID
    ds_mixed = DotaDraftDataset.from_tensors(ds_mixed_tensors, vidx, max_item_len=8)

    candidates = (0.0, 0.06, 0.12, 0.20, 0.30, 0.44, 0.62)
    device = torch.device("cpu")

    def _reference_multipass(
        ds: DotaDraftDataset, *, eos_penalty: float, fallback_prob: float = 0.22
    ) -> tuple[list[float], float]:
        b = ds.get_batch(
            slice(0, len(ds)), keys=("hero_idx", "is_radiant", "pos_idx", "item_target_ids")
        )
        dur0 = torch.zeros((len(ds),), dtype=torch.float32)
        with torch.no_grad():
            mem = model.encoder.forward_with_logits(
                b["hero_idx"], b["is_radiant"], b["pos_idx"], dur0
            )["slot_memory"]
        t_items = b["item_target_ids"].numpy()
        p_np = b["pos_idx"].numpy()
        true_by_p: list[list[int]] = [[] for _ in range(5)]
        for bi in range(t_items.shape[0]):
            for si in range(10):
                if int(t_items[bi, si, 0]) == PAD_ITEM_ID:
                    continue
                true_by_p[int(p_np[bi, si])].append(int((t_items[bi, si] >= 3).sum()))
        true_avg = [float(np.mean(true_by_p[p])) if true_by_p[p] else 0.0 for p in range(5)]

        best_err = [float("inf")] * 5
        best_prob = [fallback_prob] * 5
        for cand in candidates:
            dec_ids, _ = model.decode_items_greedy(
                mem,
                max_steps=7,
                bos_id=BOS_ITEM_ID,
                eos_id=EOS_ITEM_ID,
                eos_penalty=eos_penalty,
                eos_stop_prob=cand,
            )
            dec_np = dec_ids.numpy()
            pred_by_p: list[list[int]] = [[] for _ in range(5)]
            for bi in range(dec_np.shape[0]):
                for si in range(10):
                    if int(t_items[bi, si, 0]) == PAD_ITEM_ID:
                        continue
                    cnt = 0
                    for tok in dec_np[bi, si]:
                        if int(tok) == EOS_ITEM_ID:
                            break
                        if int(tok) >= 3:
                            cnt += 1
                    pred_by_p[int(p_np[bi, si])].append(cnt)
            for p_i in range(5):
                if not pred_by_p[p_i]:
                    continue
                err = abs(float(np.mean(pred_by_p[p_i])) - true_avg[p_i]) + 1e-4 * abs(
                    cand - fallback_prob
                )
                if err < best_err[p_i]:
                    best_err[p_i] = err
                    best_prob[p_i] = cand
        vec = [round(x, 3) for x in best_prob]
        return vec, round(float(np.mean(vec)), 3)

    orig_dec_fwd = model.item_decoder.forward
    for pen in (0.0, 0.35):
        ref_vec, ref_sc = _reference_multipass(ds_clean, eos_penalty=pen)

        decoder_calls = 0

        def _counting_fwd(*args: Any, **kwargs: Any) -> Any:
            nonlocal decoder_calls
            decoder_calls += 1
            return orig_dec_fwd(*args, **kwargs)

        monkeypatch.setattr(model.item_decoder, "forward", _counting_fwd)
        got_vec, got_sc = tune_eos_stop_prob_by_pos(
            model,
            ds_clean,
            device,
            max_item_len=8,
            eos_penalty=pen,
            candidates=candidates,
            batch_size=16,
        )
        monkeypatch.setattr(model.item_decoder, "forward", orig_dec_fwd)

        assert got_vec == ref_vec
        assert got_sc == ref_sc
        # Single pass runs at most max_steps decoder calls (not len(candidates) * max_steps).
        assert decoder_calls <= 7

        # Masked incomplete timelines must be skipped from BOTH true_lens and pred_lens.
        mixed_vec, mixed_sc = tune_eos_stop_prob_by_pos(
            model,
            ds_mixed,
            device,
            max_item_len=8,
            eos_penalty=pen,
            candidates=candidates,
            batch_size=16,
        )
        assert mixed_vec == ref_vec
        assert mixed_sc == ref_sc


def test_held_skill_point_after_ult_level_jump_preserves_ultimate(
    sample_vocab: dict[str, Any],
) -> None:
    vocab = copy.deepcopy(sample_vocab)
    vocab["abilities"]["by_id"]["5006"]["is_ultimate"] = True
    vidx = VocabIndex(vocab)

    row = _make_training_row(match_id=99300, start_datetime=1794820000)
    # Contiguous 1..13 timeline where the player holds lvl 11, hits lvl 12 and takes Ult rank 2 (5006)
    # first (index 10 -> level 12), then immediately spends the held point on 7314 (index 11 -> level 11).
    row["ability_learn_ids"][0] = [
        5003,
        5004,
        5003,
        5004,
        5003,
        5006,  # lvl 6: Ult rank 1 (slot 3)
        5003,
        5004,
        5004,
        7314,  # lvl 10: slot 2
        5006,  # 11th skill: Ult rank 2 -> jumps to lvl 12 (idx 11)
        7314,  # 12th skill: held point -> must land at lvl 11 (idx 10), not overwrite Ult at lvl 12
        7314,  # 13th skill: lvl 13 (idx 12)
    ]
    row["ability_learn_levels"][0] = list(range(1, 14))
    row["ability_learn_times"][0] = [60 * k for k in range(1, 14)]
    row["ability_learn_ranks"][0] = [1] * 13
    row["ability_learn_is_talent"][0] = [False] * 13

    sample = DotaDraftDataset([row], vidx)[0]
    assert sample["skill_targets"][0, 11].item() == 3  # Level 12 Ultimate preserved
    assert sample["skill_targets"][0, 10].item() == 2  # Held point placed at Level 11
    assert sample["skill_targets"][0, 12].item() == 2  # Level 13 unaffected


def test_phase1_early_stop_resume_unsmoothed_val_loss_weight_decay_and_roc_auc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_vocab: dict[str, Any]
) -> None:
    import training.train as train_mod

    vidx = VocabIndex(sample_vocab)
    rows = [
        _make_training_row(
            match_id=99400 + i,
            start_datetime=1794830000 + i * 60,
            radiant_win=(i % 2 == 0),
        )
        for i in range(40)
    ]
    train_rows, val_rows = split_rows_train_val(rows, val_split=0.25, seed=42)

    # 1. Weight decay splits exclude 1D LayerNorm/biases, scalar biases, and relative attention biases.
    spec = build_model_spec(
        vidx,
        TrainingConfig(
            d_model=32,
            nhead=4,
            num_encoder_layers=1,
            stage2_num_layers=1,
            num_decoder_layers=1,
            dim_feedforward=64,
            max_item_len=8,
        ),
    )
    model = D2OracleModel(
        spec, vidx.build_skill_mask(), skill_rank_caps=vidx.build_skill_rank_caps()
    )
    s1_groups = _build_stage1_param_groups(
        model, base_lr=1e-3, fm_lr=1e-3, weight_decay=3e-2, include_stage2=False
    )
    decayed_ids = {id(p) for g in s1_groups if g["weight_decay"] > 0.0 for p in g["params"]}
    no_decay_ids = {id(p) for g in s1_groups if g["weight_decay"] == 0.0 for p in g["params"]}
    assert id(model.encoder.final_norm.weight) in no_decay_ids
    assert id(model.encoder.s1_same_team_bias) in no_decay_ids
    assert id(model.encoder.s1_same_lane_ally_bias) in no_decay_ids
    assert id(model.encoder.s1_same_lane_opp_bias) in no_decay_ids
    assert id(model.encoder.cls_token) in no_decay_ids
    assert id(model.encoder.rad_win_bias) in no_decay_ids
    assert model.encoder.fm_lane_cnt_a is not None and model.encoder.fm_lane_cnt_b is not None
    assert id(model.encoder.fm_lane_cnt_a.weight) in no_decay_ids
    assert id(model.encoder.fm_lane_cnt_b.weight) in no_decay_ids
    assert id(model.encoder.hero_emb.weight) in decayed_ids
    assert id(model.encoder.layers[0].self_attn.q_proj.weight) in decayed_ids

    model.set_stage1_frozen(True)
    s2_groups = split_weight_decay_params(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=3e-2
    )
    s2_no_decay = {id(p) for g in s2_groups if g["weight_decay"] == 0.0 for p in g["params"]}
    s2_decay = {id(p) for g in s2_groups if g["weight_decay"] > 0.0 for p in g["params"]}
    assert not hasattr(model.encoder, "stage2_norm")
    assert id(model.encoder.s2_same_team_bias) in s2_no_decay
    assert id(model.encoder.s2_same_lane_ally_bias) in s2_no_decay
    assert id(model.encoder.s2_same_lane_opp_bias) in s2_no_decay
    assert id(model.encoder.stage2_mod_norm.weight) in s2_no_decay
    assert id(model.encoder.stage2_post_norm.weight) in s2_no_decay
    assert id(model.item_decoder.item_head.bias) in s2_no_decay
    assert id(model.item_decoder.item_head.weight) in s2_decay
    model.set_stage1_frozen(False)

    # 2. Validation _run_epoch disables win_label_smoothing & item_label_smoothing (is_train=False).
    val_ds = DotaDraftDataset(val_rows, vidx, max_item_len=8)
    val_loader = TensorBatchLoader(val_ds, batch_size=5, shuffle=False)
    cfg_smooth = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        win_label_smoothing=0.15,
        item_label_smoothing=0.15,
        use_amp=False,
    )
    cfg_plain = copy.deepcopy(cfg_smooth)
    cfg_plain.win_label_smoothing = 0.0
    cfg_plain.item_label_smoothing = 0.0
    val_smooth = _run_epoch(model, val_loader, cfg_smooth, torch.device("cpu"), stage_mode="all")
    val_plain = _run_epoch(model, val_loader, cfg_plain, torch.device("cpu"), stage_mode="all")
    assert val_smooth["loss_win"] == pytest.approx(val_plain["loss_win"], abs=1e-6)
    assert val_smooth["loss_item_ce"] == pytest.approx(val_plain["loss_item_ce"], abs=1e-6)

    # 3. Vectorized _binary_roc_auc matches exact pairwise definition including ties.
    y_true = np.array([0, 1, 1, 0, 1, 0, 1, 0], dtype=np.float64)
    y_score = np.array([0.2, 0.5, 0.5, 0.5, 0.8, 0.2, 0.9, 0.5], dtype=np.float64)
    pos_scores = y_score[y_true > 0.5]
    neg_scores = y_score[y_true <= 0.5]
    pairwise = (pos_scores[:, None] > neg_scores[None, :]).astype(np.float64) + 0.5 * (
        pos_scores[:, None] == neg_scores[None, :]
    )
    assert _binary_roc_auc(y_true, y_score) == pytest.approx(float(pairwise.mean()), abs=1e-12)

    # 4. Phase-1 early-stop persists phase1_done=True so resuming skips re-entering Phase 1.
    s1_calls = 0

    def _worsening_s1(_metrics: dict[str, float]) -> float:
        nonlocal s1_calls
        s1_calls += 1
        return float(s1_calls)

    monkeypatch.setattr(train_mod, "compute_stage1_val_score", _worsening_s1)
    orig_fit_temp = train_mod.fit_win_temperature

    def _crash_before_p2(*_args: Any, **_kwargs: Any) -> float:
        raise RuntimeError("simulated_crash_after_p1_early_stop")

    monkeypatch.setattr(train_mod, "fit_win_temperature", _crash_before_p2)

    ckpt_dir = tmp_path / "ckpt_p1_resume"
    cfg_run = TrainingConfig(
        checkpoint_dir=ckpt_dir,
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_item_len=8,
        batch_size=10,
        epochs=6,
        two_phase=True,
        stage1_epochs=5,
        stage1_patience=2,
        stage2_patience=0,
        fit_win_temperature=True,
        tune_eos_by_pos=False,
        use_amp=False,
        resume=True,
    )
    with pytest.raises(RuntimeError, match="simulated_crash_after_p1_early_stop"):
        train_from_rows(train_rows, val_rows, sample_vocab, cfg_run)

    last_ckpt = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=True)
    assert last_ckpt["epoch"] == 3
    assert last_ckpt["phase"] == 1
    assert last_ckpt["phase1_done"] is True
    assert last_ckpt["no_improve"] == 2

    monkeypatch.setattr(train_mod, "fit_win_temperature", orig_fit_temp)
    res_resumed = train_from_rows(train_rows, val_rows, sample_vocab, cfg_run)
    assert [h["phase"] for h in res_resumed["history"]] == [1, 1, 1, 2, 2, 2]
    assert [h["epoch"] for h in res_resumed["history"]] == [1, 2, 3, 4, 5, 6]
    # Phase-2 frozen-Stage-1 training skips redundant train win_auc while keeping val win_auc.
    assert "win_auc" not in res_resumed["history"][-1]["train"]
    assert "win_auc" in res_resumed["history"][-1]["val"]

    # 5. Single-phase mode (two_phase=False) also invokes fit_win_temperature when enabled.
    temp_calls = 0

    def _track_fit_temp(*args: Any, **kwargs: Any) -> float:
        nonlocal temp_calls
        temp_calls += 1
        return orig_fit_temp(*args, **kwargs)

    monkeypatch.setattr(train_mod, "fit_win_temperature", _track_fit_temp)
    cfg_single = copy.deepcopy(cfg_run)
    cfg_single.checkpoint_dir = tmp_path / "ckpt_single_cal"
    cfg_single.two_phase = False
    cfg_single.epochs = 1
    cfg_single.resume = False
    train_from_rows(train_rows, val_rows, sample_vocab, cfg_single)
    assert temp_calls == 1


def test_diagnostics_item_set_f1_econ_coverage_masked_timelines_and_curve_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_vocab: dict[str, Any]
) -> None:
    vidx = VocabIndex(sample_vocab)
    rows = [
        _make_training_row(
            match_id=99600 + i,
            start_datetime=1794840000 + i * 60,
            radiant_win=(i % 2 == 0),
        )
        for i in range(6)
    ]
    cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt_diag_new",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "export_diag_new",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_item_len=8,
        use_amp=False,
    )
    spec = build_model_spec(vidx, cfg)
    model = D2OracleModel(
        spec, vidx.build_skill_mask(), skill_rank_caps=vidx.build_skill_rank_caps()
    )
    ds_clean = DotaDraftDataset(rows, vidx, max_item_len=8)

    diag_clean = collect_validation_diagnostics(
        model, ds_clean, vidx, cfg, max_eval_matches=6, max_decode_matches=6
    )
    idec = diag_clean["item_decode_stats"]
    for key in ("item_set_f1", "item_set_precision", "item_set_recall"):
        assert idec[key] is not None and 0.0 <= idec[key] <= 1.0

    econ_cov = diag_clean["econ_coverage"]
    assert set(econ_cov.keys()) == {"gpm", "xpm", "kills", "deaths", "assists"}
    for feat_name, cov in econ_cov.items():
        assert cov is not None, feat_name
        total_rate = cov["below_p25_rate"] + cov["within_p25_p75_rate"] + cov["above_p75_rate"]
        assert total_rate == pytest.approx(1.0, abs=1e-3)
        assert cov["avg_iqr"] >= 0.0 and cov["p50_mae"] >= 0.0

    # Appending masked incomplete item timelines must not change avg_true_len_by_pos or item_set_f1.
    mixed_tensors = {k: torch.cat([v, v[:2].clone()], dim=0) for k, v in ds_clean._tensors.items()}
    mixed_tensors["item_target_ids"][6:] = PAD_ITEM_ID
    ds_mixed = DotaDraftDataset.from_tensors(mixed_tensors, vidx, max_item_len=8)
    diag_mixed = collect_validation_diagnostics(
        model, ds_mixed, vidx, cfg, max_eval_matches=8, max_decode_matches=8
    )
    assert diag_mixed["item_decode_stats"]["avg_true_len_by_pos"] == idec["avg_true_len_by_pos"]
    assert diag_mixed["item_decode_stats"]["item_set_f1"] == idec["item_set_f1"]

    # write_training_report renders both Item set F1/P/R and Econ coverage table in summary.md.
    report_dir = tmp_path / "report_diag_new"
    written = write_training_report(
        report_dir,
        train_result={"history": [], "spec": spec},
        cfg=cfg,
        vocab=sample_vocab,
        diagnostics=diag_clean,
    )
    md = written["summary_md"].read_text(encoding="utf-8")
    assert "Item set (non-empty valid): F1=" in md
    assert "## Econ & KDA Interval Coverage ([p25, p75])" in md
    assert "| gpm |" in md and "| assists |" in md

    # Verify plot_training_curves splits Phase-1 and Phase-2 loss_total without bridging the boundary.
    class _FakeAx:
        def __init__(self) -> None:
            self.series: list[tuple[list[Any], list[Any], str | None]] = []

        def plot(self, xs: list[Any], ys: list[Any], **kwargs: Any) -> None:
            self.series.append((list(xs), list(ys), kwargs.get("label")))

        def axvline(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def set_title(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def set_xlabel(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def grid(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def get_legend_handles_labels(self) -> tuple[list[Any], list[str]]:
            labels = [s[2] for s in self.series if s[2] is not None]
            return labels, labels

        def legend(self) -> None:
            pass

    class _FakeFig:
        def savefig(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    axes_flat = [_FakeAx() for _ in range(12)]
    fake_axes = types.SimpleNamespace(flat=axes_flat)
    fake_plt: Any = types.ModuleType("matplotlib.pyplot")
    fake_plt.subplots = lambda *_a, **_kw: (_FakeFig(), fake_axes)
    fake_plt.tight_layout = lambda: None
    fake_plt.close = lambda *_a, **_kw: None
    fake_mpl: Any = types.ModuleType("matplotlib")
    fake_mpl.pyplot = fake_plt
    monkeypatch.setitem(sys.modules, "matplotlib", fake_mpl)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_plt)

    two_phase_history = [
        {"epoch": 1, "phase": 1, "train": {"loss_total": 3.0}, "val": {"loss_total": 3.2}},
        {"epoch": 2, "phase": 1, "train": {"loss_total": 2.5}, "val": {"loss_total": 2.8}},
        {"epoch": 3, "phase": 2, "train": {"loss_total": 9.0}, "val": {"loss_total": 8.5}},
        {"epoch": 4, "phase": 2, "train": {"loss_total": 7.5}, "val": {"loss_total": 7.2}},
    ]
    plot_training_curves(two_phase_history, out_path=None, show=False)
    panel0_series = axes_flat[0].series
    labels = [lbl for _, _, lbl in panel0_series]
    assert labels == ["P1 train", "P1 val", "P2 train", "P2 val"]
    for xs, _, lbl in panel0_series:
        if lbl and lbl.startswith("P1"):
            assert xs == [1, 2]
        else:
            assert xs == [3, 4]


def test_v6_lane_rel_bias_lane_fm_equivariance_and_l2(
    sample_vocab: dict[str, Any],
) -> None:
    torch.manual_seed(29)
    vocab = copy.deepcopy(sample_vocab)
    base_hero = copy.deepcopy(vocab["heroes"]["by_id"]["1"])
    vocab["heroes"]["num_heroes"] = 14
    vocab["heroes"]["id_to_idx"] = {str(i): i for i in range(1, 15)}
    vocab["heroes"]["idx_to_id"] = [None, *list(range(1, 15))]
    vocab["heroes"]["by_id"] = {}
    for hid in range(1, 15):
        hm = copy.deepcopy(base_hero)
        hm["id"] = hid
        hm["idx"] = hid
        hm["short_name"] = f"hero_{hid}"
        hm["display_name"] = f"Hero {hid}"
        vocab["heroes"]["by_id"][str(hid)] = hm

    vidx = VocabIndex(vocab)
    cfg = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=2,
        stage2_num_layers=2,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        stage1_pair_dim=8,
        stage1_lane_pair_dim=8,
        stage1_pair_dropout=0.0,
        max_item_len=8,
    )
    spec = build_model_spec(vidx, cfg)
    model = D2OracleModel(
        spec, vidx.build_skill_mask(), skill_rank_caps=vidx.build_skill_rank_caps()
    )
    enc = model.encoder
    assert enc.fm_lane_cnt_a is not None and enc.fm_lane_cnt_b is not None

    # Verify exact lane mask structure
    ally_pairs = {
        (int(i), int(j)) for i, j in torch.nonzero(enc.same_lane_ally_mask > 0.5, as_tuple=False)
    }
    assert ally_pairs == {(0, 4), (4, 0), (2, 3), (3, 2), (5, 9), (9, 5), (7, 8), (8, 7)}
    opp_pairs = {
        (int(i), int(j)) for i, j in torch.nonzero(enc.same_lane_opp_mask > 0.5, as_tuple=False)
    }
    expected_opp = {
        (0, 7),
        (0, 8),
        (4, 7),
        (4, 8),
        (7, 0),
        (8, 0),
        (7, 4),
        (8, 4),
        (1, 6),
        (6, 1),
        (2, 5),
        (2, 9),
        (3, 5),
        (3, 9),
        (5, 2),
        (9, 2),
        (5, 3),
        (9, 3),
    }
    assert opp_pairs == expected_opp

    with torch.no_grad():
        for bias_p in (
            enc.s1_same_team_bias,
            enc.s1_opp_team_bias,
            enc.s1_self_bias,
            enc.s1_same_lane_ally_bias,
            enc.s1_same_lane_opp_bias,
            enc.s2_same_team_bias,
            enc.s2_opp_team_bias,
            enc.s2_self_bias,
            enc.s2_same_lane_ally_bias,
            enc.s2_same_lane_opp_bias,
        ):
            torch.nn.init.normal_(bias_p, std=0.4)
        torch.nn.init.normal_(enc.fm_h_bias.weight, std=0.3)
        torch.nn.init.normal_(enc.fm_hp_bias.weight, std=0.3)
        torch.nn.init.normal_(enc.fm_lane_cnt_a.weight, std=0.5)
        torch.nn.init.normal_(enc.fm_lane_cnt_b.weight, std=0.5)
        enc.fm_lane_cnt_a.weight[0].zero_()
        enc.fm_lane_cnt_b.weight[0].zero_()
        if enc.win_res_mlp is not None:
            torch.nn.init.normal_(enc.win_res_mlp[-1].weight, std=0.15)
        enc.rad_win_bias.zero_()
        enc.win_temperature.fill_(1.35)
        enc.lane_temperature.fill_(1.75)

    model.eval()
    hero_a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
    rad = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.long)
    pos_a = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]], dtype=torch.long)
    hero_b = torch.cat([hero_a[:, 5:], hero_a[:, :5]], dim=1)
    pos_b = torch.cat([pos_a[:, 5:], pos_a[:, :5]], dim=1)
    items_a = torch.full((1, 10, 4), BOS_ITEM_ID, dtype=torch.long)
    items_a[:, :5, 1] = 3
    items_a[:, 5:, 1] = 4
    items_b = torch.cat([items_a[:, 5:], items_a[:, :5]], dim=1)

    with torch.no_grad():
        out_a = model(hero_a, rad, pos_a, items_a)
        out_b = model(hero_b, rad, pos_b, items_b)
        decomp_a = enc.decompose_win_logit(hero_a, rad, pos_a)
        decomp_b = enc.decompose_win_logit(hero_b, rad, pos_b)

    # Exact decomposition identity and Stage-1 equivariance
    reconstructed = (
        decomp_a["fm_linear"]
        + decomp_a["fm_syn"]
        + decomp_a["fm_cnt"]
        + enc.rad_win_bias.squeeze(-1)
        + decomp_a["win_res"]
    )
    assert torch.allclose(reconstructed, decomp_a["win_logit"], atol=1e-5)
    assert torch.allclose(decomp_a["fm_cnt"], -decomp_b["fm_cnt"], atol=1e-5)
    assert torch.allclose(out_a["win_logit"], -out_b["win_logit"], atol=1e-5)
    assert torch.allclose(out_a["win_prob"], 1.0 - out_b["win_prob"], atol=1e-5)
    assert torch.allclose(out_a["duration_quantiles"], out_b["duration_quantiles"], atol=1e-5)
    assert torch.allclose(out_a["lead10"], -out_b["lead10"], atol=1e-4)
    assert torch.allclose(
        out_b["lane_probs"][:, 0], out_a["lane_probs"][:, 2, [2, 1, 0]], atol=1e-5
    )
    assert torch.allclose(
        out_b["lane_probs"][:, 1], out_a["lane_probs"][:, 1, [2, 1, 0]], atol=1e-5
    )
    assert torch.allclose(
        out_b["lane_probs"][:, 2], out_a["lane_probs"][:, 0, [2, 1, 0]], atol=1e-5
    )

    # Exact Stage-2 equivariance with non-zero lane relative attention biases & lane_temperature
    for key in (
        "combat_rates",
        "econ_kda_quantiles",
        "skill_logits",
        "talent_logits",
        "slot_memory",
        "item_logits",
        "item_minutes",
    ):
        swapped_a = torch.cat([out_a[key][:, 5:], out_a[key][:, :5]], dim=1)
        assert torch.allclose(out_b[key], swapped_a, atol=1e-4), f"Equivariance failed on {key}"
    swapped_shares = torch.cat(
        [out_a["combat_shares"][:, 1:2], out_a["combat_shares"][:, 0:1]], dim=1
    )
    assert torch.allclose(out_b["combat_shares"], swapped_shares, atol=1e-5)

    # Direct-lane-only FM isolation: cross-lane pair (slot 0 vs slot 5) yields 0; direct pair (0 vs 7) yields non-zero
    cfg_lane_only = copy.deepcopy(cfg)
    cfg_lane_only.stage1_pair_dim = 0
    cfg_lane_only.stage1_lane_pair_dim = 8
    enc_lo = D2OracleEncoder(build_model_spec(vidx, cfg_lane_only), vidx.build_skill_mask())
    enc_lo.eval()
    assert enc_lo.fm_lane_cnt_a is not None and enc_lo.fm_lane_cnt_b is not None
    with torch.no_grad():
        torch.nn.init.normal_(enc_lo.fm_lane_cnt_a.weight, std=0.5)
        torch.nn.init.normal_(enc_lo.fm_lane_cnt_b.weight, std=0.5)
        enc_lo.fm_lane_cnt_a.weight[0].zero_()
        enc_lo.fm_lane_cnt_b.weight[0].zero_()
        cross_lane = torch.tensor([[1, 0, 0, 0, 0, 2, 0, 0, 0, 0]], dtype=torch.long)
        direct_lane = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 2, 0, 0]], dtype=torch.long)
        _, _, cnt_cross = enc_lo.compute_fm_win_components(cross_lane, rad, pos_a)
        _, _, cnt_direct = enc_lo.compute_fm_win_components(direct_lane, rad, pos_a)
        assert float(cnt_cross.abs().item()) == 0.0
        assert float(cnt_direct.abs().item()) > 1e-4

    # Active-batch L2 regularization must touch ONLY active heroes in fm_lane_cnt_a/b
    enc.zero_grad(set_to_none=True)
    enc.fm_l2(hero_a, pos_a, pair_l2_scale=0.4).backward()
    assert enc.fm_lane_cnt_a.weight.grad is not None and enc.fm_lane_cnt_b.weight.grad is not None
    assert float(enc.fm_lane_cnt_a.weight.grad[11:].abs().max().item()) == 0.0
    assert float(enc.fm_lane_cnt_b.weight.grad[11:].abs().max().item()) == 0.0
    assert float(enc.fm_lane_cnt_a.weight.grad[0].abs().max().item()) == 0.0
    assert float(enc.fm_lane_cnt_a.weight.grad[1:11].abs().max().item()) > 0.0
    assert float(enc.fm_lane_cnt_b.weight.grad[1:11].abs().max().item()) > 0.0


def test_v6_smooth_sigmoid_lower_quantiles_nonzero_gradients(
    sample_vocab: dict[str, Any],
) -> None:
    vidx = VocabIndex(sample_vocab)
    cfg = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_item_len=8,
    )
    spec = build_model_spec(vidx, cfg)
    enc = D2OracleEncoder(spec, vidx.build_skill_mask())
    hero_idx = torch.tensor([[1, 2, 1, 2, 1, 2, 1, 2, 1, 2]], dtype=torch.long)
    is_rad = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.long)
    pos_idx = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]], dtype=torch.long)

    for extreme_val in (-8.0, 8.0):
        with torch.no_grad():
            enc.duration_head[-1].weight.zero_()
            enc.duration_head[-1].bias.copy_(torch.tensor([20.0, extreme_val, 0.0]))
            enc.econ_kda_head[-1].weight.zero_()
            econ_bias = torch.zeros(18, dtype=torch.float32)
            econ_bias[0::3] = 5.0
            econ_bias[1::3] = extreme_val
            enc.econ_kda_head[-1].bias.copy_(econ_bias)

        enc.zero_grad(set_to_none=True)
        out = enc.forward_with_logits(hero_idx, is_rad, pos_idx)
        dur_q = out["duration_quantiles"]
        econ_q = out["econ_kda_quantiles"]

        assert torch.all(dur_q[:, 0] >= 15.0)
        assert torch.all(dur_q[:, 0] <= dur_q[:, 1])
        assert torch.all(dur_q[:, 1] <= dur_q[:, 2])
        assert torch.all(econ_q[..., 0] >= 0.0)
        assert torch.all(econ_q[..., 0] <= econ_q[..., 1])
        assert torch.all(econ_q[..., 1] <= econ_q[..., 2])

        (dur_q[:, 0].sum() + econ_q[..., 0].sum()).backward()
        assert enc.duration_head[-1].bias.grad is not None
        assert enc.econ_kda_head[-1].bias.grad is not None
        assert float(enc.duration_head[-1].bias.grad[1].abs().item()) > 0.0
        assert bool((enc.econ_kda_head[-1].bias.grad[1::3].abs() > 0.0).all().item())


def test_v6_fit_lane_temperature_calibration_diagnostics_and_onnx_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_vocab: dict[str, Any]
) -> None:
    import training.train as train_mod

    vidx = VocabIndex(sample_vocab)
    outcomes = ("RADIANT_VICTORY", "TIE", "DIRE_VICTORY")
    rows = []
    for i in range(48):
        r = _make_training_row(
            match_id=99700 + i,
            start_datetime=1794850000 + i * 60,
            radiant_win=(i % 2 == 0),
            top_lane_outcome=outcomes[i % 3],
            mid_lane_outcome=outcomes[(i + 1) % 3],
            bottom_lane_outcome=None if (i % 4 == 0) else outcomes[(i + 2) % 3],
        )
        rows.append(r)

    ds = DotaDraftDataset(rows, vidx, max_item_len=8)
    s1_loader = TensorBatchLoader(ds, batch_size=16, shuffle=False, keys=STAGE1_BATCH_KEYS)

    cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "ckpt_lane_cal",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "exp_lane_cal",
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_item_len=8,
        batch_size=16,
        epochs=2,
        two_phase=False,
        fit_win_temperature=True,
        fit_lane_temperature=True,
        use_amp=False,
        resume=False,
    )
    spec = build_model_spec(vidx, cfg)
    model = D2OracleModel(
        spec, vidx.build_skill_mask(), skill_rank_caps=vidx.build_skill_rank_caps()
    )
    # Inject strongly overconfident lane logits against balanced 3-class targets -> optimal T > 1.5
    with torch.no_grad():
        model.encoder.sidelane_head[-1].weight.zero_()
        model.encoder.sidelane_head[-1].bias.copy_(torch.tensor([5.0, 2.0, -3.0, -4.0, -4.0]))
        model.encoder.mid_sym_head[-1].weight.zero_()
        model.encoder.mid_sym_head[-1].bias.copy_(torch.tensor([4.0, 2.0, -4.0]))
        model.encoder.lane_temperature.fill_(1.0)

    def _masked_lane_nll() -> float:
        model.eval()
        tot_nll = 0.0
        tot_cnt = 0
        with torch.no_grad():
            for b in s1_loader:
                s1 = model.forward_stage1(b["hero_idx"], b["is_radiant"], b["pos_idx"])
                valid = b["lane_targets"] != IGNORE_INDEX
                nll = torch.nn.functional.nll_loss(
                    s1["lane_logits"][valid], b["lane_targets"][valid], reduction="sum"
                )
                tot_nll += float(nll.item())
                tot_cnt += int(valid.sum().item())
        return tot_nll / max(1, tot_cnt)

    nll_before = _masked_lane_nll()
    fitted_t = fit_lane_temperature(model, s1_loader, torch.device("cpu"), min_samples=64)
    nll_after = _masked_lane_nll()
    assert fitted_t > 1.5
    assert float(model.encoder.lane_temperature.item()) == pytest.approx(fitted_t, abs=1e-6)
    assert nll_after < nll_before - 0.5

    # Export with calibrated lane_temperature and confirm ONNX parity + diagnostics reporting
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cfg.checkpoint_dir / "lane_cal.pt"
    (cfg.checkpoint_dir / "vocab.json").write_text(json.dumps(sample_vocab), encoding="utf-8")
    torch.save(
        {"epoch": 1, "spec": spec.to_dict(), "model_state_dict": model.state_dict()}, ckpt_path
    )
    export_to_onnx(ckpt_path, cfg.export_dir)
    parity = verify_onnx_parity(ckpt_path, cfg.export_dir, atol=1e-4)
    assert parity["passed"] is True

    diag = collect_validation_diagnostics(
        ckpt_path, ds, vidx, cfg, max_eval_matches=16, max_decode_matches=4
    )
    assert diag["stage1_breakdown"]["lanes"]["temperature"] == pytest.approx(
        round(fitted_t, 4), abs=1e-4
    )
    report_dir = tmp_path / "report_lane_cal"
    written = write_training_report(
        report_dir,
        train_result={"history": [], "spec": spec},
        cfg=cfg,
        vocab=sample_vocab,
        diagnostics=diag,
    )
    md = written["summary_md"].read_text(encoding="utf-8")
    assert f"Lanes (T={round(fitted_t, 4)})" in md

    # Verify both single-phase and two-phase training invoke fit_lane_temperature when enabled
    lane_cal_calls = 0
    orig_fit_lane = train_mod.fit_lane_temperature

    def _track_lane_cal(*args: Any, **kwargs: Any) -> float:
        nonlocal lane_cal_calls
        lane_cal_calls += 1
        return orig_fit_lane(*args, **kwargs)

    monkeypatch.setattr(train_mod, "fit_lane_temperature", _track_lane_cal)
    train_rows, val_rows = split_rows_train_val(rows, val_split=0.25, seed=42)

    cfg_single = copy.deepcopy(cfg)
    cfg_single.checkpoint_dir = tmp_path / "ckpt_lane_single"
    cfg_single.two_phase = False
    cfg_single.epochs = 1
    cfg_single.tune_eos_by_pos = False
    train_from_rows(train_rows, val_rows, sample_vocab, cfg_single)
    assert lane_cal_calls == 1

    cfg_two = copy.deepcopy(cfg_single)
    cfg_two.checkpoint_dir = tmp_path / "ckpt_lane_two"
    cfg_two.two_phase = True
    cfg_two.epochs = 2
    cfg_two.stage1_epochs = 1
    train_from_rows(train_rows, val_rows, sample_vocab, cfg_two)
    assert lane_cal_calls == 2


def test_v6_decoder_forward_shared_memory_matches_standard_forward(
    sample_vocab: dict[str, Any],
) -> None:
    torch.manual_seed(31)
    vidx = VocabIndex(sample_vocab)
    cfg = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=2,
        dim_feedforward=64,
        dropout=0.0,
        max_item_len=10,
    )
    spec = build_model_spec(vidx, cfg)
    model = D2OracleModel(
        spec, vidx.build_skill_mask(), skill_rank_caps=vidx.build_skill_rank_caps()
    )
    model.eval()
    dec = model.item_decoder

    for bsz in (1, 3):
        for seq_len in (1, 5, 10):
            slot_memory = torch.randn((bsz, 10, spec.d_model), dtype=torch.float32)
            # Zero empty slots on the last batch item to verify partial-draft key-padding parity
            slot_memory[-1, 6:, :] = 0.0
            items = torch.full((bsz, 10, seq_len), BOS_ITEM_ID, dtype=torch.long)
            if seq_len > 1:
                items[:, :, 1:] = torch.randint(
                    3, spec.item_vocab_size, (bsz, 10, seq_len - 1), dtype=torch.long
                )

            with torch.no_grad():
                fast_logits, fast_mins = dec.forward_shared_memory(items, slot_memory)

                expanded = (
                    slot_memory.unsqueeze(1)
                    .expand(bsz, 10, 10, spec.d_model)
                    .reshape(bsz * 10, 10, spec.d_model)
                )
                target_slots = (
                    torch.arange(10, dtype=torch.long).unsqueeze(0).expand(bsz, 10).reshape(-1)
                )
                ref_logits_flat, ref_mins_flat = dec(
                    expanded, target_slots, items.reshape(bsz * 10, seq_len)
                )
                ref_logits = ref_logits_flat.view(bsz, 10, seq_len, spec.item_vocab_size)
                ref_mins = ref_mins_flat.view(bsz, 10, seq_len, spec.item_vocab_size)

            assert torch.allclose(fast_logits, ref_logits, atol=1e-5)
            assert torch.allclose(fast_mins, ref_mins, atol=1e-5)

    # Gradient parity between forward_shared_memory and standard forward
    slot_mem_a = torch.randn((2, 10, spec.d_model), requires_grad=True)
    slot_mem_b = slot_mem_a.detach().clone().requires_grad_(True)
    items_g = torch.full((2, 10, 4), BOS_ITEM_ID, dtype=torch.long)
    items_g[:, :, 1:] = 3

    dec.zero_grad(set_to_none=True)
    fl, fm = dec.forward_shared_memory(items_g, slot_mem_a)
    (fl.sum() + fm.sum()).backward()
    fast_grads = {name: p.grad.clone() for name, p in dec.named_parameters() if p.grad is not None}
    assert slot_mem_a.grad is not None
    fast_mem_grad = slot_mem_a.grad.clone()

    dec.zero_grad(set_to_none=True)
    exp_b = slot_mem_b.unsqueeze(1).expand(2, 10, 10, spec.d_model).reshape(20, 10, spec.d_model)
    ts = torch.arange(10, dtype=torch.long).unsqueeze(0).expand(2, 10).reshape(-1)
    rl, rm = dec(exp_b, ts, items_g.reshape(20, 4))
    (rl.sum() + rm.sum()).backward()
    assert slot_mem_b.grad is not None
    assert torch.allclose(fast_mem_grad, slot_mem_b.grad, atol=1e-4)
    for name, p in dec.named_parameters():
        if name in fast_grads:
            assert p.grad is not None
            assert torch.allclose(fast_grads[name], p.grad, atol=1e-4), f"Grad mismatch on {name}"


def test_v6_phase2_ema_trains_selects_best_and_preserves_checkpoint_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_vocab: dict[str, Any]
) -> None:
    import training.train as train_mod

    rows = [
        _make_training_row(
            match_id=99850 + i,
            start_datetime=1794860000 + i * 60,
            radiant_win=(i % 2 == 0),
        )
        for i in range(16)
    ]
    train_rows, val_rows = split_rows_train_val(rows, val_split=0.25, seed=42)

    # Force EMA validation pass (2nd call per Phase-2 epoch) to score strictly lower than raw pass
    s2_eval_idx = 0

    def _ema_wins_score(_metrics: dict[str, float]) -> float:
        nonlocal s2_eval_idx
        s2_eval_idx += 1
        return 2.0 if (s2_eval_idx % 2 == 1) else 1.0

    monkeypatch.setattr(train_mod, "compute_stage2_val_score", _ema_wins_score)

    ckpt_dir = tmp_path / "ckpt_ema"
    export_dir = tmp_path / "exp_ema"
    cfg = TrainingConfig(
        checkpoint_dir=ckpt_dir,
        data_dir=tmp_path / "data",
        export_dir=export_dir,
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_item_len=8,
        batch_size=4,
        epochs=3,
        two_phase=True,
        stage1_epochs=1,
        stage2_ema_decay=0.95,
        lr=1e-2,
        tune_eos_by_pos=False,
        use_amp=False,
        resume=False,
    )
    res = train_from_rows(train_rows, val_rows, sample_vocab, cfg)
    assert s2_eval_idx == 4  # 2 Phase-2 epochs x (raw + EMA)
    assert res["best_val_metrics"] is not None
    assert res["best_val_metrics"]["val_selection_score"] == pytest.approx(1.0)

    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=True)
    last_ckpt = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=True)
    # Checkpoint schema remains identical; best.pt holds EMA weights while last.pt holds raw weights
    assert set(best_ckpt.keys()) == {
        "model_state_dict",
        "spec",
        "epoch",
        "metrics",
        "best_stage1_score",
        "phase",
    }
    assert "ema_state_dict" not in last_ckpt
    assert not torch.allclose(
        best_ckpt["model_state_dict"]["item_decoder.item_head.weight"],
        last_ckpt["model_state_dict"]["item_decoder.item_head.weight"],
        atol=1e-7,
    )

    # Export EMA best.pt and verify full ONNX parity
    export_to_onnx(ckpt_dir / "best.pt", export_dir)
    parity = verify_onnx_parity(ckpt_dir / "best.pt", export_dir, atol=1e-4)
    assert parity["passed"] is True

    # Resume Phase 2 cleanly from last.pt for one more epoch
    cfg_resume = copy.deepcopy(cfg)
    cfg_resume.epochs = 4
    cfg_resume.resume = True
    res2 = train_from_rows(train_rows, val_rows, sample_vocab, cfg_resume)
    assert [h["epoch"] for h in res2["history"]] == [1, 2, 3, 4]
    assert [h["phase"] for h in res2["history"]] == [1, 2, 2, 2]


def test_ghost_scepter_omission_preserves_item_build_while_real_missing_item_masks(
    sample_vocab: dict[str, Any],
) -> None:
    vocab = copy.deepcopy(sample_vocab)
    next_idx = int(vocab["items"]["vocab_size"])
    vocab["items"]["by_id"]["37"] = {
        "idx": next_idx,
        "id": 37,
        "short_name": "ghost",
        "display_name": "Ghost Scepter",
        "cost": 1500,
    }
    vocab["items"]["id_to_idx"]["37"] = next_idx
    vocab["items"]["vocab_size"] = next_idx + 1
    vidx = VocabIndex(vocab)

    row = _make_training_row(match_id=99801, start_datetime=1795000000)
    # Slot 0 ends with Ghost Scepter (37) missing from key_item_ids -> must NOT mask slot 0 build.
    row["final_items"][0] = [1, 37, 0, 0, 0, 0, 0]
    row["key_item_ids"][0] = [1]
    row["key_item_times"][0] = [600]
    # Slot 1 ends with BKB (116) missing from key_item_ids -> MUST mask slot 1 build.
    row["final_items"][1] = [1, 116, 0, 0, 0, 0, 0]
    row["key_item_ids"][1] = [1]
    row["key_item_times"][1] = [600]

    ds = DotaDraftDataset([row], vidx, max_item_len=8)
    item0 = ds[0]["item_target_ids"]
    assert int(item0[0, 0].item()) != PAD_ITEM_ID
    assert int(item0[1, 0].item()) == PAD_ITEM_ID


def test_fm_l2_halves_synergy_penalty_relative_to_counters(
    sample_vocab: dict[str, Any],
) -> None:
    vidx = VocabIndex(sample_vocab)
    cfg = TrainingConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        stage2_num_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_item_len=8,
        stage1_pair_dim=4,
        stage1_lane_pair_dim=0,
    )
    assert TrainingConfig().stage1_pair_dropout == pytest.approx(0.16)
    assert TrainingConfig().fm_pair_l2_scale == pytest.approx(0.25)

    enc = D2OracleEncoder(build_model_spec(vidx, cfg), vidx.build_skill_mask())
    assert enc.fm_syn is not None and enc.fm_cnt_a is not None and enc.fm_cnt_b is not None
    with torch.no_grad():
        enc.fm_h_bias.weight.zero_()
        enc.fm_hp_bias.weight.zero_()
        enc.fm_syn.weight.fill_(1.0)
        enc.fm_syn.weight[0].zero_()
        enc.fm_cnt_a.weight.zero_()
        enc.fm_cnt_b.weight.zero_()

    hero_idx = torch.tensor([[1, 2, 1, 2, 1, 2, 1, 2, 1, 2]], dtype=torch.long)
    pos_idx = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]], dtype=torch.long)
    syn_active = float(enc.fm_l2(hero_idx, pos_idx, pair_l2_scale=0.25).item())
    syn_fallback = float(enc.fm_l2(pair_l2_scale=0.25).item())

    with torch.no_grad():
        enc.fm_syn.weight.zero_()
        enc.fm_cnt_a.weight.fill_(1.0)
        enc.fm_cnt_a.weight[0].zero_()

    cnt_active = float(enc.fm_l2(hero_idx, pos_idx, pair_l2_scale=0.25).item())
    cnt_fallback = float(enc.fm_l2(pair_l2_scale=0.25).item())
    assert syn_active == pytest.approx(0.5 * cnt_active, rel=1e-6)
    assert syn_fallback == pytest.approx(0.5 * cnt_fallback, rel=1e-6)
