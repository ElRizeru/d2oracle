"""ONNX-compatible Two-Stage Multi-Task Transformer model for Dota 2 draft prediction."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.config import (
    CS_PER_MIN_SCALE,
    DPM_HPM_SCALE,
    DURATION_CENTER_MIN,
    DURATION_SCALE_MIN,
    GOLD_XP_LEAD_SCALE,
    GPM_XPM_SCALE,
    MAX_DURATION_OVERRIDE_MIN,
    MIN_MATCH_DURATION_MIN,
    ModelSpec,
)


class ExplicitMultiheadAttention(nn.Module):
    """Standard QKV multi-head attention using explicit matmul/softmax (ONNX-safe)."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = query.shape
        k_len = key.shape[1]

        q = self.q_proj(query).view(bsz, q_len, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, k_len, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, k_len, self.nhead, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            scores = scores + attn_bias
        probs = F.softmax(scores, dim=-1)
        probs = self.attn_drop(probs)

        ctx = torch.matmul(probs, v)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.out_proj(ctx)

    def forward_shared_kv(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attend [B*S, T, d] queries against shared [B, M, d] keys/values."""
        bsz = key.shape[0]
        n_streams, q_len, _ = query.shape
        n_slots = n_streams // bsz
        k_len = key.shape[1]

        q = self.q_proj(query).view(bsz, n_slots * q_len, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, k_len, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, k_len, self.nhead, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            scores = scores + attn_bias
        probs = F.softmax(scores, dim=-1)
        probs = self.attn_drop(probs)

        ctx = torch.matmul(probs, v)
        ctx = ctx.transpose(1, 2).contiguous().view(n_streams, q_len, self.d_model)
        return self.out_proj(ctx)


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer encoder layer."""

    def __init__(
        self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = ExplicitMultiheadAttention(d_model, nhead, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop1(self.self_attn(h, h, h, attn_bias=attn_bias))
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerDecoderBlock(nn.Module):
    """Pre-LN Transformer decoder layer with causal self-attention and draft cross-attention."""

    def __init__(
        self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = ExplicitMultiheadAttention(d_model, nhead, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = ExplicitMultiheadAttention(d_model, nhead, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        causal_bias: torch.Tensor,
        mem_key_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop1(self.self_attn(h, h, h, attn_bias=causal_bias))
        h = self.norm2(x)
        x = x + self.drop2(self.cross_attn(h, memory, memory, attn_bias=mem_key_bias))
        x = x + self.ffn(self.norm3(x))
        return x

    def forward_shared_memory(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        causal_bias: torch.Tensor,
        mem_key_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode [B*S, T, d] streams against shared [B, M, d] memory without repeating K/V."""
        h = self.norm1(x)
        x = x + self.drop1(self.self_attn(h, h, h, attn_bias=causal_bias))
        h = self.norm2(x)
        x = x + self.drop2(
            self.cross_attn.forward_shared_kv(h, memory, memory, attn_bias=mem_key_bias)
        )
        x = x + self.ffn(self.norm3(x))
        return x


class CausalSkillHead(nn.Module):
    """Per-level base skill predictor with causal ExplicitMultiheadAttention rank refinement."""

    def __init__(
        self,
        d_model: int,
        num_skill_classes: int,
        *,
        d_skill: int = 64,
        nhead: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_skill = d_skill
        self.num_skill_classes = num_skill_classes

        self.base_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.base_head = nn.Linear(d_model, 18 * num_skill_classes)

        self.ctx_proj = nn.Linear(d_model, d_skill)
        self.prob_rank_proj = nn.Linear(num_skill_classes * 2, d_skill)
        self.level_emb = nn.Embedding(18, d_skill)

        self.norm1 = nn.LayerNorm(d_skill)
        self.attn = ExplicitMultiheadAttention(d_skill, nhead, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_skill)
        self.ff = nn.Sequential(
            nn.Linear(d_skill, d_skill * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_skill * 2, d_skill),
            nn.Dropout(dropout),
        )
        self.out_norm = nn.LayerNorm(d_skill)
        self.delta_head = nn.Linear(d_skill, num_skill_classes)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

        causal = torch.triu(torch.ones(18, 18, dtype=torch.float32), diagonal=1) * -1e4
        self.register_buffer("causal_bias", causal.view(1, 1, 18, 18))
        self.register_buffer(
            "strict_lower", torch.tril(torch.ones(18, 18, dtype=torch.float32), diagonal=-1)
        )

    def forward(
        self,
        cond_slot_memory: torch.Tensor,
        valid_mask: torch.Tensor,
        bias_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_slots, _ = cond_slot_memory.shape
        n = bsz * n_slots

        base_h = self.base_mlp(cond_slot_memory)
        base_raw = self.base_head(base_h).view(bsz, n_slots, 18, self.num_skill_classes)
        base_masked = base_raw * valid_mask + bias_mask
        base_probs = F.softmax(base_masked.reshape(n, 18, self.num_skill_classes), dim=-1)
        # Zero completely masked (skipped) hero levels before cumulative rank aggregation
        active_levels = torch.clamp(
            valid_mask.reshape(n, 18, self.num_skill_classes).sum(dim=-1, keepdim=True),
            max=1.0,
        )
        base_probs = base_probs * active_levels
        # Expected points already spent per class strictly before level l via static ONNX MatMul
        prev_ranks = torch.matmul(self.strict_lower, base_probs) / 4.0

        h = (
            self.ctx_proj(base_h).reshape(n, 1, self.d_skill)
            + self.level_emb.weight.unsqueeze(0)
            + self.prob_rank_proj(torch.cat([base_probs, prev_ranks], dim=-1))
        )
        h_norm = self.norm1(h)
        h = h + self.drop1(self.attn(h_norm, h_norm, h_norm, attn_bias=self.causal_bias))
        h = h + self.ff(self.norm2(h))
        delta = self.delta_head(self.out_norm(h)).view(bsz, n_slots, 18, self.num_skill_classes)
        return base_raw + delta


def _derive_skill_rank_caps_from_mask(
    skill_mask: torch.Tensor,
    invoker_idx: int | None = None,
) -> torch.Tensor:
    """Derive [H+1, 18, C] legal cumulative rank caps from hero skill_mask."""
    n_heroes, n_lvls, num_cls = skill_mask.shape
    mask_b = skill_mask.bool()
    caps = torch.zeros((n_heroes, n_lvls, num_cls), dtype=torch.float32)

    basic_caps = torch.tensor(
        [min(4, (lvl + 1) // 2) for lvl in range(1, n_lvls + 1)], dtype=torch.float32
    )
    invoker_orb_caps = torch.tensor(
        [min(8, (lvl + 1) // 2) for lvl in range(1, n_lvls + 1)], dtype=torch.float32
    )
    std_ult_caps = torch.tensor([0] * 5 + [1] * 6 + [2] * 6 + [3], dtype=torch.float32)[:n_lvls]
    meepo_ult_caps = torch.tensor([0] + [1] * 8 + [2] * 7 + [3] * 2, dtype=torch.float32)[:n_lvls]
    attr_caps = torch.tensor([0] * 5 + [7] * 13, dtype=torch.float32)[:n_lvls]

    skill_cls_end = max(0, num_cls - 2)
    for c in range(skill_cls_end):
        m_c = mask_b[:, :, c]  # [H+1, 18]
        is_basic = m_c[:, 0]
        is_meepo_ult = (~m_c[:, 0]) & m_c[:, 1]
        is_std_ult = (
            (~m_c[:, :5].any(dim=1)) & m_c[:, 5] if n_lvls > 5 else torch.zeros_like(is_basic)
        )

        caps[is_basic, :, c] = basic_caps
        caps[is_meepo_ult, :, c] = meepo_ult_caps
        caps[is_std_ult, :, c] = std_ult_caps

    if invoker_idx is not None and 0 < invoker_idx < n_heroes:
        for c in range(min(3, skill_cls_end)):
            if mask_b[invoker_idx, 0, c]:
                caps[invoker_idx, :, c] = invoker_orb_caps

    if num_cls >= 2:
        attr_valid = mask_b[:, :, num_cls - 1].any(dim=1)
        caps[attr_valid, :, num_cls - 1] = attr_caps
    return caps


class D2OracleEncoder(nn.Module):
    """Two-stage draft encoder: side-equivariant Stage 1 + BilinearFM, side-equivariant Stage 2."""

    SCENARIO_DIM = (
        16  # own_win(1) + dur_norm(1) + own_lanes(9) + own_lead10_norm(2) + own_slot_lane(3)
    )

    def __init__(
        self,
        spec: ModelSpec,
        skill_mask: torch.BoolTensor,
        *,
        skill_rank_caps: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        self._stage1_frozen = False
        d = spec.d_model
        d_s1 = max(16, d // 2)
        stage1_drop = min(0.35, spec.dropout * 1.5) if spec.dropout > 0.0 else 0.0
        pair_drop = float(spec.stage1_pair_dropout) if spec.dropout > 0.0 else 0.0

        # ---- Stage 1 side-equivariant backbone (no team_emb; relative attention bias instead) ----
        self.hero_emb = nn.Embedding(spec.num_heroes + 1, d)
        self.pos_emb = nn.Embedding(5, d)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls_token, std=0.02)

        self.s1_same_team_bias = nn.Parameter(torch.zeros(1, spec.nhead, 1, 1))
        self.s1_opp_team_bias = nn.Parameter(torch.zeros(1, spec.nhead, 1, 1))
        self.s1_self_bias = nn.Parameter(torch.zeros(1, spec.nhead, 1, 1))
        self.s1_same_lane_ally_bias = nn.Parameter(torch.zeros(1, spec.nhead, 1, 1))
        self.s1_same_lane_opp_bias = nn.Parameter(torch.zeros(1, spec.nhead, 1, 1))
        self.s1_cls_self_bias = nn.Parameter(torch.zeros(1, spec.nhead, 1, 1))
        self.s1_cls_to_slot_bias = nn.Parameter(torch.zeros(1, spec.nhead, 1, 1))
        self.s1_slot_to_cls_bias = nn.Parameter(torch.zeros(1, spec.nhead, 1, 1))

        self.emb_drop = nn.Dropout(stage1_drop)
        self.layers = nn.ModuleList(
            [
                TransformerEncoderBlock(d, spec.nhead, spec.dim_feedforward, dropout=stage1_drop)
                for _ in range(spec.num_encoder_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)

        # ONNX-safe role lookup matrix & symmetry buffers
        self.register_buffer("pos_eye", torch.eye(5, dtype=torch.float32))
        self.register_buffer(
            "pair_off_diag", (1.0 - torch.eye(10, dtype=torch.float32)).unsqueeze(0)
        )
        same_lane_ally = torch.zeros((10, 10), dtype=torch.float32)
        for i_slot, j_slot in ((0, 4), (4, 0), (2, 3), (3, 2), (5, 9), (9, 5), (7, 8), (8, 7)):
            same_lane_ally[i_slot, j_slot] = 1.0
        self.register_buffer("same_lane_ally_mask", same_lane_ally)

        same_lane_opp = torch.zeros((10, 10), dtype=torch.float32)
        for rad_slots, dire_slots in (((0, 4), (7, 8)), ((1,), (6,)), ((2, 3), (5, 9))):
            for r_slot in rad_slots:
                for d_slot in dire_slots:
                    same_lane_opp[r_slot, d_slot] = 1.0
                    same_lane_opp[d_slot, r_slot] = 1.0
        self.register_buffer("same_lane_opp_mask", same_lane_opp)

        # ONNX-safe canonical position -> [Own_Offlane(0), Mid(1), Own_Safelane(2)] mapping
        self.register_buffer("rad_pos_to_lane", torch.tensor([2, 1, 0, 0, 2], dtype=torch.long))
        self.register_buffer(
            "econ_scale",
            torch.tensor(
                [[[[GPM_XPM_SCALE], [GPM_XPM_SCALE], [CS_PER_MIN_SCALE], [1.0], [1.0], [1.0]]]],
                dtype=torch.float32,
            ),
        )
        # Post-Stage-1 temperature calibration scalars baked into ONNX outputs
        self.register_buffer("win_temperature", torch.ones(1, dtype=torch.float32))
        self.register_buffer("lane_temperature", torch.ones(1, dtype=torch.float32))

        # ---- Stage 1 heads (standalone BilinearFM for win + factorized symmetric match heads) ----
        self.pair_dim = int(spec.stage1_pair_dim)
        self.lane_pair_dim = int(spec.stage1_lane_pair_dim)
        self.fm_h_bias = nn.Embedding(spec.num_heroes + 1, 1)
        self.fm_hp_bias = nn.Embedding((spec.num_heroes + 1) * 5, 1)
        nn.init.zeros_(self.fm_h_bias.weight)
        nn.init.zeros_(self.fm_hp_bias.weight)
        if self.pair_dim > 0 or self.lane_pair_dim > 0:
            self.fm_drop: nn.Dropout | None = nn.Dropout(pair_drop)
        else:
            self.fm_drop = None

        if self.pair_dim > 0:
            self.fm_syn: nn.Embedding | None = nn.Embedding(spec.num_heroes + 1, self.pair_dim)
            self.fm_cnt_a: nn.Embedding | None = nn.Embedding(spec.num_heroes + 1, self.pair_dim)
            self.fm_cnt_b: nn.Embedding | None = nn.Embedding(spec.num_heroes + 1, self.pair_dim)
            # Scale by team-size (1/sqrt(5)) instead of crushing 1/sqrt(pair_dim) so initial
            # synergy/counter logit std is ~0.06-0.08 with healthy pairwise gradients.
            nn.init.normal_(self.fm_syn.weight, std=0.08)
            nn.init.normal_(self.fm_cnt_a.weight, std=0.07)
            nn.init.normal_(self.fm_cnt_b.weight, std=0.07)
            with torch.no_grad():
                for fm_emb in (self.fm_syn, self.fm_cnt_a, self.fm_cnt_b):
                    fm_emb.weight[0].zero_()
            self.fm_scale = 1.0 / math.sqrt(5.0)
        else:
            self.fm_syn = None
            self.fm_cnt_a = None
            self.fm_cnt_b = None
            self.fm_scale = 1.0

        if self.lane_pair_dim > 0:
            self.fm_lane_cnt_a: nn.Embedding | None = nn.Embedding(
                spec.num_heroes + 1, self.lane_pair_dim, padding_idx=0
            )
            self.fm_lane_cnt_b: nn.Embedding | None = nn.Embedding(
                spec.num_heroes + 1, self.lane_pair_dim, padding_idx=0
            )
            nn.init.normal_(self.fm_lane_cnt_a.weight, std=0.02)
            nn.init.normal_(self.fm_lane_cnt_b.weight, std=0.02)
            with torch.no_grad():
                self.fm_lane_cnt_a.weight[0].zero_()
                self.fm_lane_cnt_b.weight[0].zero_()
            self.fm_lane_scale = 1.0 / math.sqrt(9.0)
        else:
            self.fm_lane_cnt_a = None
            self.fm_lane_cnt_b = None
            self.fm_lane_scale = 1.0
        self.rad_win_bias = nn.Parameter(torch.zeros(1, 1))

        self.win_trunk_scale = float(spec.stage1_win_trunk_scale)
        if self.win_trunk_scale > 0.0:
            self.win_res_mlp = nn.Sequential(
                nn.Linear(4 * d, 96),
                nn.GELU(),
                nn.Dropout(0.35 if spec.dropout > 0.0 else 0.0),
                nn.Linear(96, 1),
            )
            nn.init.zeros_(self.win_res_mlp[-1].weight)
            nn.init.zeros_(self.win_res_mlp[-1].bias)
        else:
            self.win_res_mlp = None

        # Compact shared Stage-1 head bottleneck (d -> d_s1) cuts ~2 MB while sharpening lane inductive bias
        self.s1_head_proj = nn.Sequential(
            nn.Linear(d, d_s1),
            nn.GELU(),
        )
        self.duration_head = nn.Sequential(
            nn.Linear(3 * d_s1, d_s1),
            nn.GELU(),
            nn.Dropout(stage1_drop),
            nn.Linear(d_s1, 3),
        )
        nn.init.constant_(self.duration_head[-1].bias, 0.0)
        with torch.no_grad():
            self.duration_head[-1].bias[0] = 23.0  # ~38 min initial median (15 + softplus(23))

        # Shared Safelane-vs-Offlane MLP with all 4 2v2 cross-differences:
        # [cls, safe0, safe4, off2, off3, safe0-off2, safe0-off3, safe4-off2, safe4-off3]
        self.sidelane_head = nn.Sequential(
            nn.Linear(9 * d_s1, d_s1),
            nn.GELU(),
            nn.Dropout(stage1_drop),
            nn.Linear(d_s1, 5),
        )
        # Antisymmetric advantage (stomp, win) + symmetric spread baseline (stomp, win, tie)
        self.mid_adv_head = nn.Sequential(
            nn.Linear(4 * d_s1, d_s1),
            nn.GELU(),
            nn.Dropout(stage1_drop),
            nn.Linear(d_s1, 2),
        )
        self.mid_sym_head = nn.Sequential(
            nn.Linear(3 * d_s1, max(8, d_s1 // 2)),
            nn.GELU(),
            nn.Dropout(stage1_drop),
            nn.Linear(max(8, d_s1 // 2), 3),
        )
        self.lead10_head = nn.Sequential(
            nn.Linear(4 * d_s1, d_s1),
            nn.GELU(),
            nn.Dropout(stage1_drop),
            nn.Linear(d_s1, 2),
        )

        # ---- Dedicated side-equivariant Stage 2 backbone & Scenario Conditioning Bridge ----
        self.s2_hero_emb = nn.Embedding(spec.num_heroes + 1, d)
        self.s2_pos_emb = nn.Embedding(5, d)
        self.s2_same_team_bias = nn.Parameter(torch.zeros(1, spec.nhead, 1, 1))
        self.s2_opp_team_bias = nn.Parameter(torch.zeros(1, spec.nhead, 1, 1))
        self.s2_self_bias = nn.Parameter(torch.zeros(1, spec.nhead, 1, 1))
        self.s2_same_lane_ally_bias = nn.Parameter(torch.zeros(1, spec.nhead, 1, 1))
        self.s2_same_lane_opp_bias = nn.Parameter(torch.zeros(1, spec.nhead, 1, 1))
        self.s2_hp_fuse = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.GELU(),
        )
        self.s2_in_proj = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.LayerNorm(d),
        )

        self.scenario_mlp = nn.Sequential(
            nn.Linear(self.SCENARIO_DIM, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.scenario_film = nn.Linear(d, 2 * d)
        self.stage2_fuse = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Dropout(spec.dropout),
            nn.Linear(d, d),
        )
        self.stage2_mod_norm = nn.LayerNorm(d)
        self.stage2_post_norm = nn.LayerNorm(d)
        n_s2_layers = int(spec.stage2_num_layers) if spec.use_stage2_block else 0
        self.stage2_layers = nn.ModuleList(
            [
                TransformerEncoderBlock(d, spec.nhead, spec.dim_feedforward, dropout=spec.dropout)
                for _ in range(n_s2_layers)
            ]
        )
        self.stage2_out_norm = nn.LayerNorm(d)

        # ---- Stage 2 per-hero heads (conditioned on detached/scheduled Stage-1 scenario) ----
        self.combat_rate_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(spec.dropout),
            nn.Linear(d, 4),
        )
        nn.init.constant_(self.combat_rate_head[-1].bias, 1.0)
        self.combat_share_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(spec.dropout),
            nn.Linear(d, 4),
        )
        self.econ_kda_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(spec.dropout),
            nn.Linear(d, 6 * 3),
        )
        nn.init.constant_(self.econ_kda_head[-1].bias, 0.0)
        with torch.no_grad():
            # Initialize median offsets for realistic initial GPM/XPM/CS/K/D/A magnitudes
            init_q50 = (5.0, 5.5, 4.0, 1.5, 1.2, 2.5)
            for idx_m, val in enumerate(init_q50):
                self.econ_kda_head[-1].bias[idx_m * 3] = val

        self.skill_head = CausalSkillHead(
            d, spec.num_skill_classes, d_skill=64, nhead=4, dropout=spec.dropout
        )
        self.talent_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(spec.dropout),
            nn.Linear(d, 4 * 2),
        )

        # Float mask buffers (1.0/0.0 multiply + 0.0/-1e4 bias avoids bool ops and float32 ULP drift)
        valid = skill_mask.to(torch.float32)
        bias = torch.where(skill_mask, 0.0, -1e4).to(torch.float32)
        self.register_buffer("skill_mask_valid", valid)
        self.register_buffer("skill_mask_bias", bias)
        caps = (
            skill_rank_caps.to(torch.float32)
            if skill_rank_caps is not None
            else _derive_skill_rank_caps_from_mask(skill_mask)
        )  # Pass vidx.build_skill_rank_caps() for exact Invoker orb caps.
        self.register_buffer("skill_rank_caps", caps)

    def _stage1_submodules(self) -> tuple[nn.Module, ...]:
        mods: list[nn.Module] = [
            self.hero_emb,
            self.pos_emb,
            self.emb_drop,
            self.layers,
            self.final_norm,
            self.fm_h_bias,
            self.fm_hp_bias,
            self.s1_head_proj,
            self.duration_head,
            self.sidelane_head,
            self.mid_adv_head,
            self.mid_sym_head,
            self.lead10_head,
        ]
        if self.fm_drop is not None:
            mods.append(self.fm_drop)
        if self.fm_syn is not None:
            assert self.fm_cnt_a is not None
            assert self.fm_cnt_b is not None
            mods.extend([self.fm_syn, self.fm_cnt_a, self.fm_cnt_b])
        if self.fm_lane_cnt_a is not None:
            assert self.fm_lane_cnt_b is not None
            mods.extend([self.fm_lane_cnt_a, self.fm_lane_cnt_b])
        if self.win_res_mlp is not None:
            mods.append(self.win_res_mlp)
        return tuple(mods)

    def _stage1_raw_parameters(self) -> tuple[nn.Parameter, ...]:
        return (
            self.cls_token,
            self.s1_same_team_bias,
            self.s1_opp_team_bias,
            self.s1_self_bias,
            self.s1_same_lane_ally_bias,
            self.s1_same_lane_opp_bias,
            self.s1_cls_self_bias,
            self.s1_cls_to_slot_bias,
            self.s1_slot_to_cls_bias,
            self.rad_win_bias,
        )

    def fm_parameters(self) -> list[nn.Parameter]:
        """Return BilinearFM + Radiant win bias parameters (optimized without AdamW weight_decay)."""
        params: list[nn.Parameter] = [
            self.fm_h_bias.weight,
            self.fm_hp_bias.weight,
            self.rad_win_bias,
        ]
        if self.fm_syn is not None:
            assert self.fm_cnt_a is not None and self.fm_cnt_b is not None
            params.extend([self.fm_syn.weight, self.fm_cnt_a.weight, self.fm_cnt_b.weight])
        if self.fm_lane_cnt_a is not None:
            assert self.fm_lane_cnt_b is not None
            params.extend([self.fm_lane_cnt_a.weight, self.fm_lane_cnt_b.weight])
        return params

    def stage1_parameters(self) -> list[nn.Parameter]:
        """Return every trainable Parameter belonging to Stage 1."""
        seen: set[int] = set()
        out: list[nn.Parameter] = []
        for p in self._stage1_raw_parameters():
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
        for mod in self._stage1_submodules():
            for p in mod.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
        return out

    def fm_l2(
        self,
        hero_idx: torch.Tensor | None = None,
        pos_idx: torch.Tensor | None = None,
        *,
        pair_l2_scale: float = 0.25,
    ) -> torch.Tensor:
        """Compute active-batch per-sample L2 penalty with decoupled pair scaling."""
        p_scale = float(pair_l2_scale)
        if hero_idx is not None:
            active = (hero_idx > 0).to(torch.float32)  # [B, 10]
            denom = float(max(1, hero_idx.shape[0]))
            h_b = self.fm_h_bias(hero_idx).squeeze(-1).float()
            reg = (h_b.pow(2) * active).sum() / denom
            if pos_idx is not None:
                hp_b = self.fm_hp_bias(hero_idx * 5 + pos_idx).squeeze(-1).float()
                reg = reg + 2.0 * (hp_b.pow(2) * active).sum() / denom
            if p_scale > 0.0:
                if self.fm_syn is not None:
                    assert self.fm_cnt_a is not None and self.fm_cnt_b is not None
                    u = self.fm_syn(hero_idx).float()
                    ca = self.fm_cnt_a(hero_idx).float()
                    cb = self.fm_cnt_b(hero_idx).float()
                    # Halve synergy L2 relative to counters (10 same-team pairs vs 25 cross-team pairs).
                    pair_sq = (
                        0.5 * u.pow(2).sum(dim=-1) + ca.pow(2).sum(dim=-1) + cb.pow(2).sum(dim=-1)
                    )
                    reg = reg + p_scale * (pair_sq * active).sum() / denom
                if self.fm_lane_cnt_a is not None:
                    assert self.fm_lane_cnt_b is not None
                    la = self.fm_lane_cnt_a(hero_idx).float()
                    lb = self.fm_lane_cnt_b(hero_idx).float()
                    lane_sq = la.pow(2).sum(dim=-1) + lb.pow(2).sum(dim=-1)
                    reg = reg + p_scale * (lane_sq * active).sum() / denom
            return reg

        # Fallback when invoked without batch indices: normalized per-hero average penalty
        inv_h = 10.0 / float(max(1, self.spec.num_heroes))
        reg = (
            self.fm_h_bias.weight[1:].pow(2).sum()
            + 2.0 * self.fm_hp_bias.weight[5:].pow(2).sum() / 5.0
        ) * inv_h
        if p_scale > 0.0:
            if self.fm_syn is not None:
                assert self.fm_cnt_a is not None and self.fm_cnt_b is not None
                pair_sum = (
                    0.5 * self.fm_syn.weight[1:].pow(2).sum()
                    + self.fm_cnt_a.weight[1:].pow(2).sum()
                    + self.fm_cnt_b.weight[1:].pow(2).sum()
                )
                reg = reg + p_scale * pair_sum * inv_h
            if self.fm_lane_cnt_a is not None:
                assert self.fm_lane_cnt_b is not None
                lane_sum = (
                    self.fm_lane_cnt_a.weight[1:].pow(2).sum()
                    + self.fm_lane_cnt_b.weight[1:].pow(2).sum()
                )
                reg = reg + p_scale * lane_sum * inv_h
        return reg

    def set_stage1_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze Stage-1 backbone & heads, keeping frozen Stage-1 in eval mode."""
        self._stage1_frozen = bool(frozen)
        for param in self._stage1_raw_parameters():
            param.requires_grad_(not frozen)
        for mod in self._stage1_submodules():
            for param in mod.parameters():
                param.requires_grad_(not frozen)
            if frozen:
                mod.eval()

    def train(self, mode: bool = True) -> D2OracleEncoder:
        super().train(mode)
        if mode and self._stage1_frozen:
            for mod in self._stage1_submodules():
                mod.eval()
        return self

    def compute_fm_win_components(
        self,
        hero_idx: torch.Tensor,
        is_radiant: torch.Tensor,
        pos_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact team-antisymmetric BilinearFM (linear, synergy, counter) logits."""
        dtype = torch.float32
        active = (hero_idx > 0).to(dtype)  # [B, 10]
        rad_w = is_radiant.to(dtype) * active
        dire_w = (1.0 - is_radiant.to(dtype)) * active
        team_sign = rad_w - dire_w

        h_b = self.fm_h_bias(hero_idx).squeeze(-1).to(dtype)
        hp_b = self.fm_hp_bias(hero_idx * 5 + pos_idx).squeeze(-1).to(dtype)
        linear = ((h_b + hp_b) * team_sign).sum(dim=1, keepdim=True)

        act_3d = active.unsqueeze(-1)
        rw_3d = rad_w.unsqueeze(-1)
        dw_3d = dire_w.unsqueeze(-1)

        if self.fm_syn is not None:
            assert (
                self.fm_cnt_a is not None and self.fm_cnt_b is not None and self.fm_drop is not None
            )
            u = self.fm_drop(self.fm_syn(hero_idx).to(dtype)) * act_3d
            sum_r = (u * rw_3d).sum(dim=1)
            sq_r = ((u * u) * rw_3d).sum(dim=1)
            sum_d = (u * dw_3d).sum(dim=1)
            sq_d = ((u * u) * dw_3d).sum(dim=1)
            syn = (
                0.5
                * (
                    (sum_r * sum_r - sq_r).sum(dim=1, keepdim=True)
                    - (sum_d * sum_d - sq_d).sum(dim=1, keepdim=True)
                )
                * self.fm_scale
            )

            ca = self.fm_drop(self.fm_cnt_a(hero_idx).to(dtype)) * act_3d
            cb = self.fm_drop(self.fm_cnt_b(hero_idx).to(dtype)) * act_3d
            ca_r = (ca * rw_3d).sum(dim=1)
            cb_r = (cb * rw_3d).sum(dim=1)
            ca_d = (ca * dw_3d).sum(dim=1)
            cb_d = (cb * dw_3d).sum(dim=1)
            cnt = (
                (ca_r * cb_d).sum(dim=1, keepdim=True) - (cb_r * ca_d).sum(dim=1, keepdim=True)
            ) * self.fm_scale
        else:
            syn = torch.zeros_like(linear)
            cnt = torch.zeros_like(linear)

        if self.fm_lane_cnt_a is not None:
            assert self.fm_lane_cnt_b is not None and self.fm_drop is not None
            la = self.fm_drop(self.fm_lane_cnt_a(hero_idx).to(dtype)) * act_3d
            lb = self.fm_drop(self.fm_lane_cnt_b(hero_idx).to(dtype)) * act_3d
            la_r = la[:, :5, :] * rw_3d[:, :5, :]
            lb_r = lb[:, :5, :] * rw_3d[:, :5, :]
            la_d = la[:, 5:, :] * dw_3d[:, 5:, :]
            lb_d = lb[:, 5:, :] * dw_3d[:, 5:, :]
            lane_m = self.same_lane_opp_mask[:5, 5:].to(dtype).unsqueeze(0)  # [1, 5, 5]
            lane_ab = torch.matmul(la_r, lb_d.transpose(1, 2))
            lane_ba = torch.matmul(lb_r, la_d.transpose(1, 2))
            lane_cnt = ((lane_ab - lane_ba) * lane_m).sum(dim=(1, 2)).unsqueeze(
                -1
            ) * self.fm_lane_scale
            cnt = cnt + lane_cnt

        return linear, syn, cnt

    def compute_fm_win_logit(
        self,
        hero_idx: torch.Tensor,
        is_radiant: torch.Tensor,
        pos_idx: torch.Tensor,
        *,
        include_map_bias: bool = True,
    ) -> torch.Tensor:
        """Compute exact team-antisymmetric BilinearFM win logit (+ optional map side bias)."""
        linear, syn, cnt = self.compute_fm_win_components(hero_idx, is_radiant, pos_idx)
        logit = linear + syn + cnt
        if include_map_bias:
            logit = logit + self.rad_win_bias.to(torch.float32)
        return logit

    @torch.no_grad()
    def decompose_win_logit(
        self,
        hero_idx: torch.Tensor,
        is_radiant: torch.Tensor,
        pos_idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Decompose Stage-1 win logit into linear, synergy, counter, and trunk residual terms."""
        linear, syn, cnt = self.compute_fm_win_components(hero_idx, is_radiant, pos_idx)
        s1 = self.forward_stage1(hero_idx, is_radiant, pos_idx)
        fm_total = linear + syn + cnt + self.rad_win_bias.to(torch.float32)
        win_res = s1["win_logit"].float() - fm_total
        return {
            "fm_linear": linear.squeeze(-1),
            "fm_syn": syn.squeeze(-1),
            "fm_cnt": cnt.squeeze(-1),
            "win_res": win_res.squeeze(-1),
            "win_logit": s1["win_logit"].float().squeeze(-1),
        }

    def _compute_lane_logits5(
        self,
        cls_p: torch.Tensor,
        slot_proj: torch.Tensor,
        is_radiant: torch.Tensor,
        pos_idx: torch.Tensor,
        active_w: torch.Tensor,
    ) -> torch.Tensor:
        """Predict 5-class ordinal lane logits [Top, Mid, Bot] x [RadStomp..DireStomp] cleanly."""
        pos_onehot = self.pos_eye[pos_idx].to(slot_proj.dtype)  # [B, 10, 5]
        rad_mask = is_radiant.to(slot_proj.dtype).unsqueeze(-1) * active_w  # [B, 10, 1]
        dire_mask = (1.0 - is_radiant.to(slot_proj.dtype)).unsqueeze(-1) * active_w

        rad_pos_w = pos_onehot * rad_mask
        dire_pos_w = pos_onehot * dire_mask
        rad_by_pos = torch.bmm(rad_pos_w.transpose(1, 2), slot_proj) / rad_pos_w.sum(dim=1).clamp(
            min=1.0
        ).unsqueeze(-1)  # [B, 5, d_s1]
        dire_by_pos = torch.bmm(dire_pos_w.transpose(1, 2), slot_proj) / dire_pos_w.sum(
            dim=1
        ).clamp(min=1.0).unsqueeze(-1)  # [B, 5, d_s1]

        # Bot lane: Radiant Safe (0, 4) vs Dire Off (2, 3) with all 4 2v2 cross-differences
        r0, r4 = rad_by_pos[:, 0, :], rad_by_pos[:, 4, :]
        d2, d3 = dire_by_pos[:, 2, :], dire_by_pos[:, 3, :]
        bot_in = torch.cat(
            [cls_p, r0, r4, d2, d3, r0 - d2, r0 - d3, r4 - d2, r4 - d3],
            dim=-1,
        )
        bot_logits5 = self.sidelane_head(bot_in)

        # Top lane: Dire Safe (0, 4) vs Radiant Off (2, 3), mirrored to Radiant-view classes
        d0, d4 = dire_by_pos[:, 0, :], dire_by_pos[:, 4, :]
        r2, r3 = rad_by_pos[:, 2, :], rad_by_pos[:, 3, :]
        top_in = torch.cat(
            [cls_p, d0, d4, r2, r3, d0 - r2, d0 - r3, d4 - r2, d4 - r3],
            dim=-1,
        )
        top_raw5 = self.sidelane_head(top_in)
        top_logits5 = torch.cat(
            [
                top_raw5[:, 4:5],
                top_raw5[:, 3:4],
                top_raw5[:, 2:3],
                top_raw5[:, 1:2],
                top_raw5[:, 0:1],
            ],
            dim=-1,
        )

        # Mid lane: antisymmetric advantage (stomp, win) + symmetric spread baseline (stomp, win, tie)
        m_r = rad_by_pos[:, 1, :]
        m_d = dire_by_pos[:, 1, :]
        adv_r = self.mid_adv_head(torch.cat([cls_p, m_r, m_d, m_r - m_d], dim=-1))
        adv_d = self.mid_adv_head(torch.cat([cls_p, m_d, m_r, m_d - m_r], dim=-1))
        adv = 0.5 * (adv_r - adv_d)  # [B, 2]: [stomp_adv, win_adv]
        sym = self.mid_sym_head(
            torch.cat([cls_p, 0.5 * (m_r + m_d), torch.abs(m_r - m_d)], dim=-1)
        )  # [B, 3]: [stomp_base, win_base, tie_base]
        mid_logits5 = torch.cat(
            [
                sym[:, 0:1] + adv[:, 0:1],
                sym[:, 1:2] + adv[:, 1:2],
                sym[:, 2:3],
                sym[:, 1:2] - adv[:, 1:2],
                sym[:, 0:1] - adv[:, 0:1],
            ],
            dim=-1,
        )
        return torch.stack([top_logits5, mid_logits5, bot_logits5], dim=1)  # [B, 3, 5]

    def _build_team_relative_scenario(
        self,
        scen_win: torch.Tensor,
        dur_norm: torch.Tensor,
        scen_lanes: torch.Tensor,
        lead10_norm: torch.Tensor,
        is_radiant: torch.Tensor,
        pos_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Build [B, 10, 16] side-equivariant per-slot team-relative Stage-1 scenario vector."""
        bsz = is_radiant.shape[0]
        rad_f = is_radiant.to(scen_win.dtype).unsqueeze(-1)  # [B, 10, 1]
        team_sign = 2.0 * rad_f - 1.0  # +1 Radiant, -1 Dire

        rad_win_exp = scen_win.unsqueeze(1).expand(bsz, 10, 1)
        own_win = torch.where(rad_f > 0.5, rad_win_exp, 1.0 - rad_win_exp)
        dur_exp = dur_norm.unsqueeze(1).expand(bsz, 10, 1)
        own_lead10 = lead10_norm.unsqueeze(1).expand(bsz, 10, 2) * team_sign

        # Canonical lane order per team: [Own_Offlane, Mid, Own_Safelane] with [OwnWin, Even, OppWin].
        # Radiant: [Top, Mid, Bot] with [Rad, Even, Dire].
        # Dire:    [Bot, Mid, Top] with [Dire, Even, Rad] -> exact mirror symmetry under team swap!
        lanes_rad_view = scen_lanes.unsqueeze(1).expand(bsz, 10, 3, 3)
        lanes_dire_cls = torch.cat(
            [lanes_rad_view[..., 2:3], lanes_rad_view[..., 1:2], lanes_rad_view[..., 0:1]],
            dim=-1,
        )
        lanes_dire_view = torch.cat(
            [
                lanes_dire_cls[:, :, 2:3, :],
                lanes_dire_cls[:, :, 1:2, :],
                lanes_dire_cls[:, :, 0:1, :],
            ],
            dim=2,
        )
        own_lanes = torch.where(rad_f.unsqueeze(-1) > 0.5, lanes_rad_view, lanes_dire_view)

        # Under canonical [Own_Offlane(0), Mid(1), Own_Safelane(2)], pos 0..4 maps to [2, 1, 0, 0, 2]
        slot_lane_idx = self.rad_pos_to_lane[pos_idx]
        own_slot_lane = torch.gather(
            own_lanes,
            dim=2,
            index=slot_lane_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, 10, 1, 3),
        ).squeeze(2)

        return torch.cat(
            [own_win, dur_exp, own_lanes.reshape(bsz, 10, 9), own_lead10, own_slot_lane],
            dim=-1,
        )

    def _build_slot_rel_bias(
        self,
        is_radiant: torch.Tensor,
        same_team_bias: torch.Tensor,
        opp_team_bias: torch.Tensor,
        self_bias: torch.Tensor,
        same_lane_ally_bias: torch.Tensor,
        same_lane_opp_bias: torch.Tensor,
    ) -> torch.Tensor:
        """Build [B, H, 10, 10] side-equivariant slot-to-slot relative attention bias."""
        rad_f = is_radiant.to(torch.float32)
        dire_f = 1.0 - rad_f
        same = rad_f.unsqueeze(2) * rad_f.unsqueeze(1) + dire_f.unsqueeze(2) * dire_f.unsqueeze(1)
        off_diag = self.pair_off_diag
        diag = 1.0 - off_diag
        lane_ally = self.same_lane_ally_mask.unsqueeze(0).unsqueeze(0)
        lane_opp = self.same_lane_opp_mask.unsqueeze(0).unsqueeze(0)
        return (
            (same * off_diag).unsqueeze(1) * same_team_bias
            + ((1.0 - same) * off_diag).unsqueeze(1) * opp_team_bias
            + diag.unsqueeze(1) * self_bias
            + lane_ally * same_lane_ally_bias
            + lane_opp * same_lane_opp_bias
        )

    def _encode_stage2_memory(
        self,
        s1_slot_memory: torch.Tensor,
        hero_idx: torch.Tensor,
        is_radiant: torch.Tensor,
        pos_idx: torch.Tensor,
        scenario_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse dedicated side-equivariant Stage-2 embeddings, FiLM scenario, and Stage-2 Transformer."""
        bsz = hero_idx.shape[0]
        s2_h = self.s2_hero_emb(hero_idx)
        s2_p = self.s2_pos_emb(pos_idx)
        active_f = (hero_idx > 0).to(s2_h.dtype)  # [B, 10]
        active_w = active_f.unsqueeze(-1)
        s2_hp = self.s2_hp_fuse(torch.cat([s2_h, s2_p, s2_h * s2_p], dim=-1))
        s2_tok = s2_hp * active_w

        base_mem = self.s2_in_proj(torch.cat([s1_slot_memory, s2_tok], dim=-1))

        scen_feat = self.scenario_mlp(scenario_vec.to(base_mem.dtype))
        gamma, beta = self.scenario_film(scen_feat).chunk(2, dim=-1)
        gamma = torch.tanh(gamma)

        modulated = self.stage2_mod_norm(base_mem * (1.0 + gamma) + beta)
        delta = self.stage2_fuse(torch.cat([modulated, scen_feat], dim=-1))
        out = self.stage2_post_norm(modulated + delta)

        if len(self.stage2_layers) > 0:
            s2_rel_bias = self._build_slot_rel_bias(
                is_radiant,
                self.s2_same_team_bias,
                self.s2_opp_team_bias,
                self.s2_self_bias,
                self.s2_same_lane_ally_bias,
                self.s2_same_lane_opp_bias,
            )  # [B, H, 10, 10]
            s2_key_bias = ((1.0 - (hero_idx > 0).to(torch.float32)) * -1e4).view(bsz, 1, 1, 10)
            s2_attn_bias = s2_rel_bias + s2_key_bias
            for layer in self.stage2_layers:
                out = layer(out, attn_bias=s2_attn_bias)
            out = self.stage2_out_norm(out)
        # Re-zero empty slots cleanly for partial drafts and downstream decoder key masking
        return out * active_w

    def forward_stage1(
        self,
        hero_idx: torch.Tensor,
        is_radiant: torch.Tensor,
        pos_idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run side-equivariant Stage-1 backbone, BilinearFM, and match-level heads."""
        bsz = hero_idx.shape[0]
        active_f = (hero_idx > 0).to(torch.float32)  # [B, 10]
        slot_emb = (self.hero_emb(hero_idx) + self.pos_emb(pos_idx)) * active_f.unsqueeze(-1).to(
            self.hero_emb.weight.dtype
        )
        cls = self.cls_token.expand(bsz, -1, -1)
        x = self.emb_drop(torch.cat([cls, slot_emb], dim=1))

        # Side-equivariant relative attention bias + <PAD> key masking
        slot_to_slot = self._build_slot_rel_bias(
            is_radiant,
            self.s1_same_team_bias,
            self.s1_opp_team_bias,
            self.s1_self_bias,
            self.s1_same_lane_ally_bias,
            self.s1_same_lane_opp_bias,
        )  # [B, H, 10, 10]
        top_row = torch.cat(
            [
                self.s1_cls_self_bias.expand(bsz, -1, 1, 1),
                self.s1_cls_to_slot_bias.expand(bsz, -1, 1, 10),
            ],
            dim=-1,
        )
        bot_rows = torch.cat(
            [self.s1_slot_to_cls_bias.expand(bsz, -1, 10, 1), slot_to_slot],
            dim=-1,
        )
        rel_bias = torch.cat([top_row, bot_rows], dim=2)  # [B, H, 11, 11]

        ones_cls = torch.ones((bsz, 1), device=hero_idx.device, dtype=torch.float32)
        active_tok = torch.cat([ones_cls, active_f], dim=1)  # [B, 11]
        key_pad_bias = ((1.0 - active_tok) * -1e4).view(bsz, 1, 1, 11)
        attn_bias = rel_bias + key_pad_bias

        for layer in self.layers:
            x = layer(x, attn_bias=attn_bias)
        x = self.final_norm(x)

        cls_out = x[:, 0, :]
        active_w = active_f.to(x.dtype).unsqueeze(-1)
        slot_memory = x[:, 1:, :] * active_w  # [B, 10, d]

        rad_w = is_radiant.to(slot_memory.dtype).unsqueeze(-1) * active_w
        dire_w = (1.0 - is_radiant.to(slot_memory.dtype)).unsqueeze(-1) * active_w
        rad_pool = (slot_memory * rad_w).sum(dim=1) / rad_w.sum(dim=1).clamp(min=1.0)
        dire_pool = (slot_memory * dire_w).sum(dim=1) / dire_w.sum(dim=1).clamp(min=1.0)

        # Standalone BilinearFM (+ optional bounded antisymmetric trunk residual with full detach)
        win_logit = self.compute_fm_win_logit(hero_idx, is_radiant, pos_idx, include_map_bias=True)
        if self.win_res_mlp is not None and self.win_trunk_scale > 0.0:
            cls_d, rp_d, dp_d = cls_out.detach(), rad_pool.detach(), dire_pool.detach()
            s_rd = self.win_res_mlp(torch.cat([cls_d, rp_d, dp_d, rp_d - dp_d], dim=-1))
            s_dr = self.win_res_mlp(torch.cat([cls_d, dp_d, rp_d, dp_d - rp_d], dim=-1))
            win_logit = win_logit + self.win_trunk_scale * torch.tanh(0.5 * (s_rd - s_dr).float())

        temp = self.win_temperature.clamp(min=0.25, max=4.0)
        win_prob = torch.sigmoid(win_logit / temp)

        # Shared bottleneck projection for compact Stage-1 match heads
        cls_p = self.s1_head_proj(cls_out)
        slot_p = self.s1_head_proj(slot_memory) * active_w
        rad_pool_p = (slot_p * rad_w).sum(dim=1) / rad_w.sum(dim=1).clamp(min=1.0)
        dire_pool_p = (slot_p * dire_w).sum(dim=1) / dire_w.sum(dim=1).clamp(min=1.0)

        # Strictly team-swap invariant duration quantiles with smooth sigmoid lower bound
        dur_in = torch.cat(
            [cls_p, 0.5 * (rad_pool_p + dire_pool_p), torch.abs(rad_pool_p - dire_pool_p)], dim=-1
        )
        dur_raw = self.duration_head(dur_in).float()
        p50 = MIN_MATCH_DURATION_MIN + F.softplus(dur_raw[:, 0:1])
        p25 = MIN_MATCH_DURATION_MIN + (p50.detach() - MIN_MATCH_DURATION_MIN) * torch.sigmoid(
            dur_raw[:, 1:2]
        )
        delta_hi = F.softplus(dur_raw[:, 2:3])
        p75 = p50.detach() + delta_hi
        duration_quantiles = torch.cat([p25, p50, p75], dim=-1)  # [B, 3]

        # 5-class ordinal mirror lanes calibrated by lane_temperature and collapsed to 3-class
        lane_logits5 = self._compute_lane_logits5(cls_p, slot_p, is_radiant, pos_idx, active_w)
        lane_temp = self.lane_temperature.clamp(min=0.05)
        scaled_lane_logits5 = lane_logits5.float() / lane_temp
        lane_probs5 = torch.softmax(scaled_lane_logits5, dim=-1)
        lane_probs = torch.stack(
            [
                lane_probs5[..., 0] + lane_probs5[..., 1],
                lane_probs5[..., 2],
                lane_probs5[..., 3] + lane_probs5[..., 4],
            ],
            dim=-1,
        )
        lane_log_probs5 = F.log_softmax(scaled_lane_logits5, dim=-1)
        lane_logits = torch.stack(
            [
                torch.logaddexp(lane_log_probs5[..., 0], lane_log_probs5[..., 1]),
                lane_log_probs5[..., 2],
                torch.logaddexp(lane_log_probs5[..., 3], lane_log_probs5[..., 4]),
            ],
            dim=-1,
        )

        # Antisymmetric @10m gold/XP leads
        l_rd = self.lead10_head(
            torch.cat([cls_p, rad_pool_p, dire_pool_p, rad_pool_p - dire_pool_p], dim=-1)
        )
        l_dr = self.lead10_head(
            torch.cat([cls_p, dire_pool_p, rad_pool_p, dire_pool_p - rad_pool_p], dim=-1)
        )
        lead10 = (0.5 * (l_rd - l_dr).float()) * GOLD_XP_LEAD_SCALE  # [B, 2]

        return {
            "win_logit": win_logit,
            "win_prob": win_prob,
            "duration_quantiles": duration_quantiles,
            "lane_logits5": lane_logits5,
            "lane_logits": lane_logits,
            "lane_probs": lane_probs,
            "lead10": lead10,
            "slot_memory": slot_memory,
        }

    def forward_with_logits(
        self,
        hero_idx: torch.Tensor,
        is_radiant: torch.Tensor,
        pos_idx: torch.Tensor,
        duration_override: torch.Tensor | None = None,
        *,
        true_win: torch.Tensor | None = None,
        true_duration_min: torch.Tensor | None = None,
        true_lane_targets: torch.Tensor | None = None,
        true_lead10: torch.Tensor | None = None,
        true_lead10_mask: torch.Tensor | None = None,
        scenario_mix: float = 0.0,
        duration_mix: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        bsz = hero_idx.shape[0]
        if duration_override is None:
            duration_override = torch.zeros(bsz, device=hero_idx.device, dtype=torch.float32)

        if self._stage1_frozen and not torch.jit.is_tracing():
            with torch.no_grad():
                stage1 = self.forward_stage1(hero_idx, is_radiant, pos_idx)
        else:
            stage1 = self.forward_stage1(hero_idx, is_radiant, pos_idx)
        win_logit = stage1["win_logit"]
        win_prob = stage1["win_prob"]
        duration_quantiles = stage1["duration_quantiles"]
        lane_logits5 = stage1["lane_logits5"]
        lane_logits = stage1["lane_logits"]
        lane_probs = stage1["lane_probs"]
        lead10 = stage1["lead10"]
        slot_memory = stage1["slot_memory"].detach()

        # ---- Detached Stage-1 scenario + optional scheduled teacher forcing + duration override ----
        scen_win = win_prob.detach()
        scen_dur = duration_quantiles[:, 1:2].detach()
        scen_lanes = lane_probs.detach()
        scen_lead10 = lead10.detach()

        if self.training and scenario_mix > 0.0 and true_win is not None:
            use_true = torch.rand((bsz, 1), device=hero_idx.device) < scenario_mix
            soft_true_win = 0.85 * true_win.view(bsz, 1) + 0.15 * scen_win
            scen_win = torch.where(use_true, soft_true_win, scen_win)
            if true_lane_targets is not None:
                valid_lane = (true_lane_targets >= 0) & use_true
                safe_idx = torch.clamp(true_lane_targets, min=0, max=2)
                lane_onehot = F.one_hot(safe_idx, num_classes=3).to(scen_lanes.dtype)
                soft_true_lanes = 0.80 * lane_onehot + 0.20 * scen_lanes
                scen_lanes = torch.where(valid_lane.unsqueeze(-1), soft_true_lanes, scen_lanes)
            if true_lead10 is not None and true_lead10_mask is not None:
                valid_lead = true_lead10_mask.bool() & use_true
                scen_lead10 = torch.where(valid_lead, true_lead10, scen_lead10)

        # Keep true-duration conditioning active across epochs with Gaussian jitter so
        # FiLM remains responsive to inference-time duration_override scenarios.
        if self.training and duration_mix > 0.0 and true_duration_min is not None:
            use_true_dur = torch.rand((bsz, 1), device=hero_idx.device) < duration_mix
            dur_jitter = torch.randn((bsz, 1), device=hero_idx.device, dtype=scen_dur.dtype) * 1.5
            noisy_true_dur = torch.clamp(
                true_duration_min.view(bsz, 1).to(scen_dur.dtype) + dur_jitter,
                min=MIN_MATCH_DURATION_MIN,
                max=MAX_DURATION_OVERRIDE_MIN,
            )
            scen_dur = torch.where(use_true_dur, noisy_true_dur, scen_dur)

        # Apply explicit duration_override when > 0 (ONNX-safe torch.where)
        override_clamped = torch.clamp(
            duration_override.view(bsz, 1),
            min=MIN_MATCH_DURATION_MIN,
            max=MAX_DURATION_OVERRIDE_MIN,
        )
        eff_dur = torch.where(duration_override.view(bsz, 1) > 0.0, override_clamped, scen_dur)

        dur_norm = (eff_dur - DURATION_CENTER_MIN) / DURATION_SCALE_MIN
        lead10_norm = torch.clamp(scen_lead10 / GOLD_XP_LEAD_SCALE, min=-15.0, max=15.0)
        scenario_vec = self._build_team_relative_scenario(
            scen_win, dur_norm, scen_lanes, lead10_norm, is_radiant, pos_idx
        )

        # ---- Stage 2 conditioning & heads ----
        cond_slot_memory = self._encode_stage2_memory(
            slot_memory, hero_idx, is_radiant, pos_idx, scenario_vec
        )

        combat_rates = F.softplus(self.combat_rate_head(cond_slot_memory).float()) * DPM_HPM_SCALE
        active_team = (hero_idx > 0).to(torch.float32).view(bsz, 2, 5, 1)
        combat_share_logits = (
            self.combat_share_head(cond_slot_memory).float().view(bsz, 2, 5, 4)
            + (1.0 - active_team) * -1e4
        )
        combat_shares = F.softmax(combat_share_logits, dim=2)

        econ_raw = self.econ_kda_head(cond_slot_memory).float().view(bsz, 10, 6, 3)
        eq50 = F.softplus(econ_raw[..., 0])
        eq25 = eq50.detach() * torch.sigmoid(econ_raw[..., 1])
        ehi = F.softplus(econ_raw[..., 2])
        eq75 = eq50.detach() + ehi
        econ_kda_quantiles = torch.stack([eq25, eq50, eq75], dim=-1) * self.econ_scale

        skill_valid = self.skill_mask_valid[hero_idx]
        skill_bias = self.skill_mask_bias[hero_idx]
        raw_skill = self.skill_head(cond_slot_memory, skill_valid, skill_bias)
        skill_logits = raw_skill * skill_valid + skill_bias
        talent_logits = self.talent_head(cond_slot_memory).view(bsz, 10, 4, 2)

        return {
            "win_logit": win_logit,
            "win_prob": win_prob,
            "duration_quantiles": duration_quantiles,
            "lane_logits5": lane_logits5,
            "lane_logits": lane_logits,
            "lane_probs": lane_probs,
            "lead10": lead10,
            "combat_rates": combat_rates,
            "combat_share_logits": combat_share_logits,
            "combat_shares": combat_shares,
            "econ_kda_quantiles": econ_kda_quantiles,
            "skill_logits": skill_logits,
            "skill_rank_caps": self.skill_rank_caps[hero_idx],
            "talent_logits": talent_logits,
            "slot_memory": cond_slot_memory,
        }

    def forward(
        self,
        hero_idx: torch.Tensor,
        is_radiant: torch.Tensor,
        pos_idx: torch.Tensor,
        duration_override: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """ONNX-friendly tuple forward across all Stage-1 and Stage-2 heads."""
        out = self.forward_with_logits(hero_idx, is_radiant, pos_idx, duration_override)
        return (
            out["win_prob"],
            out["duration_quantiles"],
            out["lane_probs"],
            out["lead10"],
            out["combat_rates"],
            out["combat_shares"],
            out["econ_kda_quantiles"],
            out["skill_logits"],
            out["talent_logits"],
            out["slot_memory"],
        )


class D2OracleItemDecoder(nn.Module):
    """Autoregressive Transformer decoder predicting key items and purchase minutes."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        d = spec.d_model

        self.item_emb = nn.Embedding(spec.item_vocab_size, d, padding_idx=0)
        self.step_emb = nn.Embedding(spec.max_item_len, d)
        self.target_proj = nn.Linear(d, d)
        self.drop = nn.Dropout(spec.dropout)

        self.layers = nn.ModuleList(
            [
                TransformerDecoderBlock(d, spec.nhead, spec.dim_feedforward, dropout=spec.dropout)
                for _ in range(spec.num_decoder_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)
        self.item_head = nn.Linear(d, spec.item_vocab_size)
        self.minute_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, spec.item_vocab_size),
        )

        # Precomputed causal additive bias [max_item_len, max_item_len]
        upper = torch.triu(
            torch.ones(spec.max_item_len, spec.max_item_len, dtype=torch.float32), diagonal=1
        )
        self.register_buffer("causal_bias", upper * -1e4)

    def forward(
        self,
        slot_memory: torch.Tensor,
        target_slot_idx: torch.Tensor,
        item_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict next_item_logits [N, T, V] and next_item_minutes [N, T, V]."""
        seq_len = item_seq.shape[1]
        gather_idx = target_slot_idx.view(-1, 1, 1).expand(-1, 1, self.spec.d_model)
        target_ctx = self.target_proj(torch.gather(slot_memory, dim=1, index=gather_idx))

        pos_weights = self.step_emb.weight[:seq_len].unsqueeze(0)
        x = self.drop(self.item_emb(item_seq) + pos_weights + target_ctx)
        causal = self.causal_bias[:seq_len, :seq_len].unsqueeze(0).unsqueeze(0)
        # Derive key-padding bias from zeroed empty slots in slot_memory without changing ONNX I/O
        mem_active = (slot_memory.abs().sum(dim=-1) > 1e-6).to(slot_memory.dtype)
        mem_key_bias = ((1.0 - mem_active) * -1e4).unsqueeze(1).unsqueeze(2)

        for layer in self.layers:
            x = layer(x, slot_memory, causal, mem_key_bias=mem_key_bias)
        x = self.final_norm(x)

        next_item_logits = self.item_head(x)
        next_item_minutes = F.softplus(self.minute_head(x).float())
        return next_item_logits, next_item_minutes

    def forward_shared_memory(
        self,
        item_input_ids: torch.Tensor,
        slot_memory: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Training fastpath for [B, 10, T] items sharing [B, 10, d] draft memory."""
        bsz, n_slots, seq_len = item_input_ids.shape
        flat_items = item_input_ids.reshape(bsz * n_slots, seq_len)
        target_ctx = self.target_proj(slot_memory).reshape(bsz * n_slots, 1, self.spec.d_model)

        pos_weights = self.step_emb.weight[:seq_len].unsqueeze(0)
        x = self.drop(self.item_emb(flat_items) + pos_weights + target_ctx)
        causal = self.causal_bias[:seq_len, :seq_len].unsqueeze(0).unsqueeze(0)
        mem_active = (slot_memory.abs().sum(dim=-1) > 1e-6).to(slot_memory.dtype)
        mem_key_bias = ((1.0 - mem_active) * -1e4).unsqueeze(1).unsqueeze(2)

        for layer in self.layers:
            x = layer.forward_shared_memory(x, slot_memory, causal, mem_key_bias=mem_key_bias)
        x = self.final_norm(x)

        next_item_logits = self.item_head(x).view(bsz, n_slots, seq_len, self.spec.item_vocab_size)
        next_item_minutes = F.softplus(self.minute_head(x).float()).view(
            bsz, n_slots, seq_len, self.spec.item_vocab_size
        )
        return next_item_logits, next_item_minutes


class D2OracleModel(nn.Module):
    """Combined multi-task training module wrapping D2OracleEncoder and D2OracleItemDecoder."""

    def __init__(
        self,
        spec: ModelSpec,
        skill_mask: torch.BoolTensor,
        *,
        skill_rank_caps: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.encoder = D2OracleEncoder(spec, skill_mask, skill_rank_caps=skill_rank_caps)
        self.item_decoder = D2OracleItemDecoder(spec)

    def set_stage1_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze Stage-1 backbone & heads while keeping Stage-2/decoder trainable."""
        self.encoder.set_stage1_frozen(frozen)

    def forward_stage1(
        self,
        hero_idx: torch.Tensor,
        is_radiant: torch.Tensor,
        pos_idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Fast Phase-1 forward pass evaluating Stage-1 heads only."""
        return self.encoder.forward_stage1(hero_idx, is_radiant, pos_idx)

    def forward(
        self,
        hero_idx: torch.Tensor,
        is_radiant: torch.Tensor,
        pos_idx: torch.Tensor,
        item_input_ids: torch.Tensor,
        duration_override: torch.Tensor | None = None,
        *,
        true_win: torch.Tensor | None = None,
        true_duration_min: torch.Tensor | None = None,
        true_lane_targets: torch.Tensor | None = None,
        true_lead10: torch.Tensor | None = None,
        true_lead10_mask: torch.Tensor | None = None,
        scenario_mix: float = 0.0,
        duration_mix: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Full training forward pass with scenario conditioning and teacher-forced item decoding."""
        enc = self.encoder.forward_with_logits(
            hero_idx,
            is_radiant,
            pos_idx,
            duration_override,
            true_win=true_win,
            true_duration_min=true_duration_min,
            true_lane_targets=true_lane_targets,
            true_lead10=true_lead10,
            true_lead10_mask=true_lead10_mask,
            scenario_mix=scenario_mix,
            duration_mix=duration_mix,
        )
        slot_memory = enc["slot_memory"]  # [B, 10, d]
        item_logits, item_minutes = self.item_decoder.forward_shared_memory(
            item_input_ids, slot_memory
        )
        enc["item_logits"] = item_logits
        enc["item_minutes"] = item_minutes
        return enc

    @torch.no_grad()
    def decode_items_greedy(
        self,
        slot_memory: torch.Tensor,
        *,
        max_steps: int | None = None,
        bos_id: int = 1,
        eos_id: int = 2,
        eos_penalty: float | None = None,
        eos_stop_prob: float | Sequence[float] | None = None,
        pos_idx: torch.Tensor | None = None,
        max_minute: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressively decode greedy key item IDs and minutes for all 10 slots."""
        self.eval()
        bsz, _, d = slot_memory.shape
        steps = self.spec.max_item_len - 1 if max_steps is None else max_steps
        eff_eos_penalty = float(self.spec.eos_logit_penalty if eos_penalty is None else eos_penalty)
        if eos_stop_prob is None:
            raw_stop: float | Sequence[float] = (
                self.spec.eos_stop_prob_by_pos
                if self.spec.eos_stop_prob_by_pos is not None
                else self.spec.eos_stop_prob
            )
        else:
            raw_stop = eos_stop_prob
        eff_max_min = float(max_minute) if (max_minute is not None and max_minute > 0.0) else None
        device = slot_memory.device

        expanded_memory = slot_memory.unsqueeze(1).expand(bsz, 10, 10, d).reshape(bsz * 10, 10, d)
        target_slots = (
            torch.arange(10, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(bsz, 10)
            .reshape(bsz * 10)
        )

        n_streams = bsz * 10
        if isinstance(raw_stop, Sequence) and not isinstance(raw_stop, (str, bytes)):
            if len(raw_stop) != 5:
                raise ValueError(f"eos_stop_prob_by_pos must have 5 entries, got {len(raw_stop)}")
            stop_table = torch.tensor(
                [float(x) for x in raw_stop], device=device, dtype=torch.float32
            )
            if pos_idx is not None:
                flat_pos = (
                    pos_idx.to(device=device, dtype=torch.long).reshape(n_streams).clamp(0, 4)
                )
            else:
                flat_pos = target_slots % 5
            stop_thresh = stop_table[flat_pos]  # [n_streams]
            use_stop_thresh = bool((stop_thresh > 0.0).any().item())
        else:
            s_val = float(raw_stop)
            stop_thresh = torch.full((n_streams,), s_val, device=device, dtype=torch.float32)
            use_stop_thresh = s_val > 0.0

        vocab_size = self.spec.item_vocab_size
        seq = torch.full((n_streams, 1), bos_id, dtype=torch.long, device=device)
        bought_mask = torch.zeros((n_streams, vocab_size), dtype=torch.bool, device=device)
        bought_mask[:, 0] = True
        bought_mask[:, bos_id] = True
        finished = torch.zeros((n_streams,), dtype=torch.bool, device=device)
        last_min = torch.zeros((n_streams,), dtype=torch.float32, device=device)
        pred_ids: list[torch.Tensor] = []
        pred_mins: list[torch.Tensor] = []

        for step_idx in range(steps):
            logits, mins = self.item_decoder(expanded_memory, target_slots, seq)
            step_logits = logits[:, -1, :].masked_fill(bought_mask, -1e9)
            if use_stop_thresh:
                probs = F.softmax(step_logits, dim=-1)
                has_item = (step_logits[:, 3:] > -1e8).any(dim=-1)
                block_eos = has_item & (probs[:, eos_id] < stop_thresh)
                step_logits[:, eos_id] = torch.where(
                    block_eos,
                    torch.full_like(step_logits[:, eos_id], -1e9),
                    step_logits[:, eos_id],
                )
            if eff_eos_penalty != 0.0:
                step_logits[:, eos_id] = step_logits[:, eos_id] - eff_eos_penalty

            cand_tok = torch.argmax(step_logits, dim=-1)
            next_tok = torch.where(finished, torch.full_like(cand_tok, eos_id), cand_tok)
            raw_min = torch.gather(
                mins[:, -1, :].float(),
                dim=-1,
                index=next_tok.unsqueeze(-1),
            ).squeeze(-1)
            mono_min = torch.maximum(last_min, raw_min)
            if step_idx > 0 and eff_max_min is not None:
                over_budget = (~finished) & (next_tok != eos_id) & (mono_min > eff_max_min)
                next_tok = torch.where(over_budget, torch.full_like(next_tok, eos_id), next_tok)
            stop_now = finished | (next_tok == eos_id)
            next_min = torch.where(stop_now, torch.zeros_like(mono_min), mono_min)
            finished = stop_now
            last_min = torch.where(finished, last_min, next_min)

            is_item = next_tok >= 3
            safe_idx = torch.where(is_item, next_tok, torch.full_like(next_tok, eos_id))
            bought_mask.scatter_(1, safe_idx.unsqueeze(1), is_item.unsqueeze(1))
            pred_ids.append(next_tok)
            pred_mins.append(next_min)
            seq = torch.cat([seq, next_tok.unsqueeze(1)], dim=1)
            if bool(finished.all()):
                break

        out_ids = torch.stack(pred_ids, dim=1).view(bsz, 10, -1)
        out_mins = torch.stack(pred_mins, dim=1).view(bsz, 10, -1)
        return out_ids, out_mins
