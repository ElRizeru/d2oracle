"""Shared match validation primitives used by STRATZ and OpenDota validators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from shared.constants import (
    ATTRIBUTE_BONUS_ABILITY_ID,
    infer_skill_point_level,
    infer_talent_point_level,
)
from shared.vocab import ITEM_ALIAS_TARGETS


@dataclass(slots=True)
class ValidationResult:
    """Outcome of validating a raw match payload."""

    valid: bool
    retryable: bool = False
    reason: str | None = None
    record: dict[str, Any] | None = None
    player_steam_ids: list[int] = field(default_factory=list)


def _clamp(val: int | None, low: int, high: int, default: int = 0) -> int:
    if val is None:
        return default
    return max(low, min(high, int(val)))


def _parse_league_id(val: Any) -> int | None:
    """Return positive integer league_id or None if absent/zero/invalid."""
    if val is None or isinstance(val, bool):
        return None
    try:
        lid = int(val)
    except (TypeError, ValueError):
        return None
    return lid if lid > 0 else None


def _resolve_upgrade_rank_and_level(
    *,
    hero_id: int,
    aid: int,
    canon_aid: int,
    is_tal: bool,
    raw_lvl: Any,
    ab_by_id: dict[str, Any],
    rank_counts: dict[int, int],
    skill_idx: int,
    talent_idx: int,
    last_skill_lvl: int,
) -> tuple[int, int, int, int, int]:
    """Compute 1-based rank, 7.40+ hero level, and updated skill/talent cursors."""
    if is_tal:
        rank = 1
        lvl = int(raw_lvl) if raw_lvl is not None else infer_talent_point_level(talent_idx)
        return rank, lvl, skill_idx, talent_idx + 1, last_skill_lvl

    if aid == ATTRIBUTE_BONUS_ABILITY_ID:
        rank = 1
        is_ult = False
    else:
        rank = rank_counts.get(canon_aid, 0) + 1
        rank_counts[canon_aid] = rank
        ab_meta = ab_by_id.get(str(canon_aid)) or ab_by_id.get(str(aid)) or {}
        is_ult = bool(ab_meta.get("is_ultimate")) and not bool(ab_meta.get("is_innate"))

    lvl = (
        int(raw_lvl)
        if raw_lvl is not None
        else infer_skill_point_level(
            hero_id,
            skill_idx,
            is_ultimate=is_ult,
            rank=rank,
            last_skill_level=last_skill_lvl,
        )
    )
    return rank, lvl, skill_idx + 1, talent_idx, lvl


def _align_steam_ability_upgrades(
    steam_upgrades: list[dict[str, Any]],
    stratz_abilities: list[dict[str, Any]] | None,
    *,
    hero_id: int,
    vocab: dict[str, Any],
    pre_game_duration: int = 90,
) -> tuple[list[int], list[int], list[int], list[int], list[bool]]:
    """Convert Steam ability_upgrades into aligned horn-relative timelines with 1-based ranks."""
    abilities_sec = vocab.get("abilities") or {}
    ab_by_id = abilities_sec.get("by_id") or {}
    talent_id_set = {int(x) for x in (abilities_sec.get("talent_ids") or [])}
    ab_aliases = {int(k): int(v) for k, v in (abilities_sec.get("aliases") or {}).items()}

    steam_sorted = sorted(
        (
            ev
            for ev in steam_upgrades
            if isinstance(ev, dict) and ev.get("ability") is not None and int(ev["ability"]) > 0
        ),
        key=lambda ev: (int(ev.get("level") or 0), int(ev.get("time") or 0)),
    )

    stratz_raw = [
        ev
        for ev in (stratz_abilities or [])
        if isinstance(ev, dict) and ev.get("abilityId") is not None
    ]
    if any(ev.get("levelObtained") is not None for ev in stratz_raw):
        stratz_sorted = sorted(
            stratz_raw,
            key=lambda ev: (int(ev.get("levelObtained") or 0), int(ev.get("time") or 0)),
        )
    else:
        stratz_sorted = sorted(stratz_raw, key=lambda ev: int(ev.get("time") or 0))

    s_idx = 0
    last_stratz_t: int | None = None
    last_steam_t: int | None = None
    rank_counts: dict[int, int] = {}
    skill_idx = 0
    talent_idx = 0
    last_skill_lvl = 0

    a_ids: list[int] = []
    a_times: list[int] = []
    a_levels: list[int] = []
    a_ranks: list[int] = []
    a_talents: list[bool] = []

    for sev in steam_sorted:
        aid = int(sev["ability"])
        steam_t = int(sev.get("time") or 0)
        canon_aid = ab_aliases.get(aid, aid)
        is_tal = aid != ATTRIBUTE_BONUS_ABILITY_ID and (
            aid in talent_id_set or bool((ab_by_id.get(str(aid)) or {}).get("is_talent"))
        )

        matched_j: int | None = None
        for j in range(s_idx, min(len(stratz_sorted), s_idx + 3)):
            s_aid = int(stratz_sorted[j].get("abilityId") or 0)
            s_canon = ab_aliases.get(s_aid, s_aid)
            if s_aid == aid or s_canon == canon_aid or (s_aid == 0 and is_tal):
                matched_j = j
                break

        if matched_j is not None:
            t = int(stratz_sorted[matched_j].get("time") or 0)
            last_stratz_t = t
            last_steam_t = steam_t
            s_idx = matched_j + 1
        elif last_stratz_t is not None and last_steam_t is not None:
            t = last_stratz_t + max(0, steam_t - last_steam_t)
        else:
            t = steam_t - int(pre_game_duration)

        rank, lvl, skill_idx, talent_idx, last_skill_lvl = _resolve_upgrade_rank_and_level(
            hero_id=hero_id,
            aid=aid,
            canon_aid=canon_aid,
            is_tal=is_tal,
            raw_lvl=None,
            ab_by_id=ab_by_id,
            rank_counts=rank_counts,
            skill_idx=skill_idx,
            talent_idx=talent_idx,
            last_skill_lvl=last_skill_lvl,
        )

        a_ids.append(aid)
        a_times.append(_clamp(t, -3600, 32000))
        a_levels.append(_clamp(lvl, 0, 30))
        a_ranks.append(_clamp(rank, 1, 10))
        a_talents.append(is_tal)

    return a_ids, a_times, a_levels, a_ranks, a_talents


def _build_item_short_to_id_map(vocab: dict[str, Any]) -> dict[str, int]:
    items_sec = vocab.get("items") or {}
    by_id = items_sec.get("by_id") or {}
    short_to_canon: dict[str, int] = {}
    for iid_str, meta in by_id.items():
        if isinstance(meta, dict) and meta.get("short_name"):
            short_to_canon[str(meta["short_name"])] = int(iid_str)
    for src_short, dst_short in ITEM_ALIAS_TARGETS.items():
        if dst_short in short_to_canon:
            short_to_canon[src_short] = short_to_canon[dst_short]
    return short_to_canon


def _extract_opendota_purchase_events(
    od_player: dict[str, Any],
    short_to_canon: dict[str, int],
) -> list[dict[str, Any]]:
    """Convert OpenDota purchase_log entries into canonical {itemId, time} events."""
    purchase_log = od_player.get("purchase_log")
    if not isinstance(purchase_log, list):
        return []
    events: list[dict[str, Any]] = []
    for ev in purchase_log:
        if not isinstance(ev, dict):
            continue
        key_short = str(ev.get("key") or "").removeprefix("item_")
        mapped_id = short_to_canon.get(key_short)
        if mapped_id is None:
            continue
        events.append({"itemId": mapped_id, "time": int(ev.get("time") or 0)})
    return events
