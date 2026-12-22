"""Match validation and canonical transformation into Parquet-ready records."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import permutations
from typing import Any

from shared.constants import (
    ATTRIBUTE_BONUS_ABILITY_ID,
    IMMORTAL_BRACKET,
    MIN_DURATION_SECONDS,
    MISSING_STAT_SENTINEL,
    POSITION_TO_INT,
    PRO_GAME_MODE,
    STEAM_ALLOWED_LEAVER_STATUSES,
    STEAM_ANONYMOUS_ACCOUNT_ID,
    STEAM_GAME_MODE_TO_NAME,
    STEAM_LOBBY_TYPE_TO_NAME,
    STRATZ_LEADS_10M_INDEX,
    VALID_PUB_GAME_MODES,
    infer_skill_point_level,
    infer_talent_point_level,
)
from shared.vocab import ITEM_ALIAS_TARGETS, extract_key_item_purchases

ALLOWED_LEAVER_STATUSES: frozenset[str] = frozenset({"NONE", "DISCONNECTED"})
MAX_PLAYBACK_RETRY_AGE_SECONDS: int = 6 * 3600
_STEAM_PERM_BUFF_SHORT_NAMES: tuple[tuple[str, str], ...] = (
    ("aghanims_shard", "aghanims_shard"),
    ("aghanims_scepter", "ultimate_scepter"),
    ("moonshard", "moon_shard"),
)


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


def _extract_player_timelines(
    player: dict[str, Any],
    *,
    require_abilities: bool = True,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]] | None, bool, str | None]:
    """Extract purchase and ability timelines from playbackData (legacy) or abilities+stats.itemPurchases."""
    pb = player.get("playbackData")
    if isinstance(pb, dict):
        purchases = pb.get("purchaseEvents")
        abilities = pb.get("abilityLearnEvents")
        if not purchases:
            return None, None, False, "empty_purchase_events"
        if require_abilities and not abilities:
            return None, None, False, "empty_ability_events"
        return purchases, abilities if isinstance(abilities, list) else [], False, None

    stats = player.get("stats")
    purchases = stats.get("itemPurchases") if isinstance(stats, dict) else None
    abilities = player.get("abilities")
    if purchases is None and not abilities:
        return None, None, False, "missing_playback_data"
    if not purchases:
        return None, None, False, "empty_purchase_events"
    if require_abilities and not abilities:
        return None, None, False, "empty_ability_events"
    return purchases, abilities if isinstance(abilities, list) else [], True, None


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


def _extract_lead_at_10m(leads: Any) -> int | None:
    """Extract Radiant team lead at 10:00 (STRATZ index 11), or None if unavailable."""
    if not isinstance(leads, list) or len(leads) <= STRATZ_LEADS_10M_INDEX:
        return None
    raw = leads[STRATZ_LEADS_10M_INDEX]
    if raw is None:
        return None
    try:
        return _clamp(int(raw), -2_000_000_000, 2_000_000_000)
    except (TypeError, ValueError):
        return None


def _extract_hero_damage_received(player: dict[str, Any]) -> int:
    """Sum physical/magical/pure hero damage received, returning MISSING_STAT_SENTINEL if absent."""
    stats = player.get("stats")
    if not isinstance(stats, dict):
        return MISSING_STAT_SENTINEL
    hd_report = stats.get("heroDamageReport")
    if not isinstance(hd_report, dict):
        return MISSING_STAT_SENTINEL
    rec = hd_report.get("receivedTotal")
    if not isinstance(rec, dict):
        return MISSING_STAT_SENTINEL
    parts = (rec.get("physicalDamage"), rec.get("magicalDamage"), rec.get("pureDamage"))
    if all(v is None for v in parts):
        return MISSING_STAT_SENTINEL
    total = sum(int(v or 0) for v in parts)
    return _clamp(total, 0, 2_000_000_000)


def _is_playback_retryable(match: dict[str, Any], now_ts: float | None = None) -> bool:
    """Retry missing playbackData only if the match was parsed recently."""
    current = time.time() if now_ts is None else float(now_ts)
    parsed_dt = int(match.get("parsedDateTime") or 0)
    if parsed_dt > 0 and current >= parsed_dt:
        return (current - parsed_dt) <= MAX_PLAYBACK_RETRY_AGE_SECONDS
    start_dt = int(match.get("startDateTime") or 0)
    if start_dt > 0 and current >= start_dt:
        return (current - start_dt) <= MAX_PLAYBACK_RETRY_AGE_SECONDS
    return True


def prevalidate_stratz_match(
    match: dict[str, Any] | None,
    *,
    active_gv_id: int,
    allowed_gv_ids: tuple[int, ...] | set[int] | list[int] | None = None,
    min_start_datetime: int = 0,
    max_start_datetime: int | None = None,
    now_ts: float | None = None,
    require_stratz_abilities: bool = False,
    allow_pro_league_from_steam: bool = False,
) -> ValidationResult:
    """Validate STRATZ match metadata, roles, teams, and purchase timelines before Steam enrichment."""
    if match is None:
        return ValidationResult(valid=False, retryable=True, reason="not_found")

    if match.get("parsedDateTime") is None:
        return ValidationResult(valid=False, retryable=True, reason="unparsed")

    valid_gvs = {int(g) for g in allowed_gv_ids} if allowed_gv_ids else {int(active_gv_id)}
    gv_id = match.get("gameVersionId")
    if gv_id is None or int(gv_id) not in valid_gvs:
        return ValidationResult(valid=False, retryable=False, reason="wrong_game_version")

    start_dt = int(match.get("startDateTime") or 0)
    if min_start_datetime > 0 and start_dt < int(min_start_datetime):
        return ValidationResult(valid=False, retryable=False, reason="before_patch_start")
    if max_start_datetime is not None and start_dt >= int(max_start_datetime):
        return ValidationResult(valid=False, retryable=False, reason="after_patch_end")

    game_mode = str(match.get("gameMode") or "")
    lobby_type = str(match.get("lobbyType") or "")
    league_id = _parse_league_id(match.get("leagueId"))
    is_pro = (league_id is not None) and (game_mode == PRO_GAME_MODE)
    pending_steam_pro = (
        allow_pro_league_from_steam
        and not is_pro
        and game_mode == PRO_GAME_MODE
        and lobby_type in ("PRACTICE", "TOURNAMENT", "")
    )

    if not is_pro and not pending_steam_pro:
        bracket = match.get("bracket")
        if bracket is None or int(bracket) != IMMORTAL_BRACKET:
            return ValidationResult(valid=False, retryable=False, reason="wrong_bracket")

    duration = match.get("durationSeconds")
    if duration is None or int(duration) < MIN_DURATION_SECONDS:
        return ValidationResult(valid=False, retryable=False, reason="short_duration")

    did_radiant_win = match.get("didRadiantWin")
    if did_radiant_win is None:
        return ValidationResult(valid=False, retryable=False, reason="missing_outcome")

    if (
        not is_pro
        and not pending_steam_pro
        and not (lobby_type == "RANKED" and game_mode in VALID_PUB_GAME_MODES)
    ):
        return ValidationResult(valid=False, retryable=False, reason="invalid_mode_or_lobby")

    players = match.get("players")
    if not isinstance(players, list) or len(players) != 10:
        return ValidationResult(valid=False, retryable=False, reason="invalid_player_count")

    radiant_count = sum(1 for p in players if p.get("isRadiant") is True)
    dire_count = sum(1 for p in players if p.get("isRadiant") is False)
    if radiant_count != 5 or dire_count != 5:
        return ValidationResult(valid=False, retryable=False, reason="invalid_team_split")

    for p in players:
        if p.get("leaverStatus") not in (None, *ALLOWED_LEAVER_STATUSES):
            return ValidationResult(valid=False, retryable=False, reason="leaver_detected")
        if p.get("position") not in POSITION_TO_INT:
            return ValidationResult(valid=False, retryable=False, reason="invalid_position")
        hero_id = p.get("heroId")
        if hero_id is None or int(hero_id) <= 0:
            return ValidationResult(valid=False, retryable=False, reason="invalid_hero")
        _purchases, _abilities, _inferred, err_reason = _extract_player_timelines(
            p, require_abilities=require_stratz_abilities
        )
        if err_reason is not None:
            retryable = (
                _is_playback_retryable(match, now_ts=now_ts)
                if err_reason == "missing_playback_data"
                else False
            )
            return ValidationResult(valid=False, retryable=retryable, reason=err_reason)

    radiant_positions = {
        POSITION_TO_INT[p["position"]] for p in players if p.get("isRadiant") is True
    }
    dire_positions = {
        POSITION_TO_INT[p["position"]] for p in players if p.get("isRadiant") is False
    }
    if len(radiant_positions) != 5 or len(dire_positions) != 5:
        return ValidationResult(valid=False, retryable=False, reason="duplicate_positions")

    return ValidationResult(valid=True)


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


def _steam_final_key_item_ids(steam_player: dict[str, Any], vocab: dict[str, Any]) -> set[int]:
    """Return canonical vocab key item IDs present in a Steam player's inventory or backpack."""
    items_sec = vocab.get("items") or {}
    valid_ids = items_sec.get("by_id") or {}
    aliases = {int(k): int(v) for k, v in (items_sec.get("aliases") or {}).items()}
    key_ids: set[int] = set()
    slots = (
        "item_0",
        "item_1",
        "item_2",
        "item_3",
        "item_4",
        "item_5",
        "backpack_0",
        "backpack_1",
        "backpack_2",
    )
    for key in slots:
        raw = steam_player.get(key)
        if not raw:
            continue
        canon = aliases.get(int(raw), int(raw))
        if str(canon) in valid_ids:
            key_ids.add(canon)

    short_to_id: dict[str, int] | None = None
    for flag_key, short_name in _STEAM_PERM_BUFF_SHORT_NAMES:
        if int(steam_player.get(flag_key) or 0) > 0:
            if short_to_id is None:
                short_to_id = {
                    str(meta["short_name"]): int(iid_str)
                    for iid_str, meta in valid_ids.items()
                    if isinstance(meta, dict) and meta.get("short_name")
                }
            canon_buff = short_to_id.get(short_name)
            if canon_buff is not None:
                key_ids.add(canon_buff)
    return key_ids


def find_missing_key_items_from_finals(
    stratz_match: dict[str, Any],
    steam_match: dict[str, Any],
    vocab: dict[str, Any],
) -> set[int]:
    """Find key items held at match end in Steam that STRATZ omitted from purchase timelines."""
    items_sec = vocab.get("items") or {}
    aliases = {int(k): int(v) for k, v in (items_sec.get("aliases") or {}).items()}

    steam_by_slot = {
        int(sp["player_slot"]): sp
        for sp in (steam_match.get("players") or [])
        if isinstance(sp, dict) and sp.get("player_slot") is not None
    }
    missing: set[int] = set()
    for p in stratz_match.get("players") or []:
        slot = p.get("playerSlot")
        if slot is None or int(slot) not in steam_by_slot:
            continue
        sp = steam_by_slot[int(slot)]
        final_key_ids = _steam_final_key_item_ids(sp, vocab)
        if not final_key_ids:
            continue
        purchases, _abs, _inf, _err = _extract_player_timelines(p, require_abilities=False)
        bought_canon = {
            aliases.get(int(ev["itemId"]), int(ev["itemId"]))
            for ev in (purchases or [])
            if ev.get("itemId") is not None
        }
        missing |= final_key_ids - bought_canon
    return missing


def _merge_opendota_missing_key_purchases(
    stratz_purchases: list[dict[str, Any]],
    steam_player: dict[str, Any] | None,
    opendota_player: dict[str, Any] | None,
    vocab: dict[str, Any],
) -> list[dict[str, Any]]:
    """Supplement STRATZ purchase events with OpenDota purchase_log for new-patch items."""
    if steam_player is None or not isinstance(opendota_player, dict):
        return stratz_purchases
    purchase_log = opendota_player.get("purchase_log")
    if not isinstance(purchase_log, list) or not purchase_log:
        return stratz_purchases

    items_sec = vocab.get("items") or {}
    aliases = {int(k): int(v) for k, v in (items_sec.get("aliases") or {}).items()}
    bought_canon = {
        aliases.get(int(ev["itemId"]), int(ev["itemId"]))
        for ev in stratz_purchases
        if ev.get("itemId") is not None
    }
    missing_key_ids = _steam_final_key_item_ids(steam_player, vocab) - bought_canon
    if not missing_key_ids:
        return stratz_purchases

    short_to_canon = _build_item_short_to_id_map(vocab)
    merged = list(stratz_purchases)
    for ev in _extract_opendota_purchase_events(opendota_player, short_to_canon):
        if ev["itemId"] in missing_key_ids:
            merged.append(ev)
    return merged


def validate_and_transform_match(
    match: dict[str, Any] | None,
    *,
    active_gv_id: int,
    active_gv_name: str,
    source: str,
    vocab: dict[str, Any],
    steam_match: dict[str, Any] | None = None,
    opendota_match: dict[str, Any] | None = None,
    allowed_gv_ids: tuple[int, ...] | set[int] | list[int] | None = None,
    min_start_datetime: int = 0,
    max_start_datetime: int | None = None,
    now_ts: float | None = None,
) -> ValidationResult:
    """Validate and merge STRATZ + Steam (+ optional OpenDota) match payloads into a Parquet row."""
    pre = prevalidate_stratz_match(
        match,
        active_gv_id=active_gv_id,
        allowed_gv_ids=allowed_gv_ids,
        min_start_datetime=min_start_datetime,
        max_start_datetime=max_start_datetime,
        now_ts=now_ts,
        require_stratz_abilities=(steam_match is None),
        allow_pro_league_from_steam=(steam_match is not None),
    )
    if not pre.valid or match is None:
        return pre

    players = match["players"]
    duration = int(match["durationSeconds"])
    did_radiant_win = bool(match["didRadiantWin"])
    game_mode = str(match.get("gameMode") or "")
    lobby_type = str(match.get("lobbyType") or "")
    league_id = _parse_league_id(match.get("leagueId"))

    steam_by_slot: dict[int, dict[str, Any]] = {}
    if steam_match is not None:
        steam_mid = steam_match.get("match_id")
        if steam_mid is None or int(steam_mid) != int(match["id"]):
            return ValidationResult(valid=False, retryable=False, reason="steam_stratz_mismatch")
        steam_dur = steam_match.get("duration")
        if steam_dur is None or int(steam_dur) < MIN_DURATION_SECONDS:
            return ValidationResult(valid=False, retryable=False, reason="short_duration")
        steam_players = steam_match.get("players")
        if not isinstance(steam_players, list) or len(steam_players) != 10:
            return ValidationResult(valid=False, retryable=False, reason="steam_stratz_mismatch")
        for sp in steam_players:
            if not isinstance(sp, dict) or sp.get("player_slot") is None:
                return ValidationResult(
                    valid=False, retryable=False, reason="steam_stratz_mismatch"
                )
            steam_by_slot[int(sp["player_slot"])] = sp

        for p in players:
            slot = int(p.get("playerSlot") if p.get("playerSlot") is not None else -1)
            sp = steam_by_slot.get(slot)
            if sp is None or int(sp.get("hero_id") or 0) != int(p["heroId"]):
                return ValidationResult(
                    valid=False, retryable=False, reason="steam_stratz_mismatch"
                )
            if sp.get("leaver_status") not in (None, *STEAM_ALLOWED_LEAVER_STATUSES):
                return ValidationResult(valid=False, retryable=False, reason="leaver_detected")
            upgrades = sp.get("ability_upgrades")
            if not isinstance(upgrades, list) or not any(
                isinstance(ev, dict) and ev.get("ability") and int(ev["ability"]) > 0
                for ev in upgrades
            ):
                return ValidationResult(valid=False, retryable=False, reason="empty_ability_events")

        duration = int(steam_dur)
        if steam_match.get("radiant_win") is not None:
            did_radiant_win = bool(steam_match["radiant_win"])
        if steam_match.get("game_mode") is not None:
            game_mode = STEAM_GAME_MODE_TO_NAME.get(int(steam_match["game_mode"]), game_mode)
        if steam_match.get("lobby_type") is not None:
            lobby_type = STEAM_LOBBY_TYPE_TO_NAME.get(int(steam_match["lobby_type"]), lobby_type)
        steam_league = _parse_league_id(steam_match.get("leagueid"))
        if steam_league is not None:
            league_id = steam_league

    is_pro = (league_id is not None) and (game_mode == PRO_GAME_MODE)
    if not is_pro:
        if not (lobby_type == "RANKED" and game_mode in VALID_PUB_GAME_MODES):
            return ValidationResult(valid=False, retryable=False, reason="invalid_mode_or_lobby")
        raw_br = match.get("bracket")
        if raw_br is None or int(raw_br) != IMMORTAL_BRACKET:
            return ValidationResult(valid=False, retryable=False, reason="wrong_bracket")

    od_by_slot: dict[int, dict[str, Any]] = {}
    if isinstance(opendota_match, dict):
        for odp in opendota_match.get("players") or []:
            if isinstance(odp, dict) and odp.get("player_slot") is not None:
                od_by_slot[int(odp["player_slot"])] = odp

    ordered = sorted(
        players,
        key=lambda p: (
            0 if p["isRadiant"] else 1,
            POSITION_TO_INT[p["position"]],
            int(p.get("playerSlot") or 0),
        ),
    )

    player_slots: list[int] = []
    is_radiant: list[bool] = []
    hero_ids: list[int] = []
    positions: list[int] = []
    variant: list[int] = []
    kills: list[int] = []
    deaths: list[int] = []
    assists: list[int] = []
    last_hits: list[int] = []
    denies: list[int] = []
    gpm: list[int] = []
    xpm: list[int] = []
    networth: list[int] = []
    levels: list[int] = []
    hero_damage: list[int] = []
    tower_damage: list[int] = []
    hero_healing: list[int] = []
    hero_damage_received: list[int] = []
    final_items: list[list[int]] = []
    purchase_item_ids: list[list[int]] = []
    purchase_times: list[list[int]] = []
    key_item_ids: list[list[int]] = []
    key_item_times: list[list[int]] = []
    ability_learn_ids: list[list[int]] = []
    ability_learn_times: list[list[int]] = []
    ability_learn_levels: list[list[int]] = []
    ability_learn_ranks: list[list[int]] = []
    ability_learn_is_talent: list[list[bool]] = []

    bfs_player_ids_set: set[int] = set()
    abilities_sec = vocab.get("abilities") or {}
    ab_by_id = abilities_sec.get("by_id") or {}
    talent_id_set = {int(x) for x in (abilities_sec.get("talent_ids") or [])}
    ab_aliases = {int(k): int(v) for k, v in (abilities_sec.get("aliases") or {}).items()}
    pre_game_dur = int(steam_match.get("pre_game_duration") or 90) if steam_match else 90

    for p in ordered:
        sid = int(p.get("steamAccountId") or 0)
        if 0 < sid != STEAM_ANONYMOUS_ACCOUNT_ID:
            bfs_player_ids_set.add(sid)

        stratz_slot = int(p.get("playerSlot") or 0)
        sp = steam_by_slot.get(stratz_slot) if steam_by_slot else None
        od_p = od_by_slot.get(stratz_slot)

        if sp is not None:
            steam_aid = int(sp.get("account_id") or 0)
            if 0 < steam_aid != STEAM_ANONYMOUS_ACCOUNT_ID:
                bfs_player_ids_set.add(steam_aid)

            pslot = _clamp(sp.get("player_slot"), 0, 255)
            rad_flag = pslot < 128
            hero_id_int = _clamp(sp.get("hero_id"), 1, 32767)
            raw_var = (
                sp.get("hero_variant") if sp.get("hero_variant") is not None else p.get("variant")
            )
            player_slots.append(pslot)
            is_radiant.append(rad_flag)
            hero_ids.append(hero_id_int)
            positions.append(POSITION_TO_INT[p["position"]])
            variant.append(_clamp(raw_var, -128, 127, default=0))
            kills.append(_clamp(sp.get("kills"), 0, 32767))
            deaths.append(_clamp(sp.get("deaths"), 0, 32767))
            assists.append(_clamp(sp.get("assists"), 0, 32767))
            last_hits.append(_clamp(sp.get("last_hits"), 0, 32767))
            denies.append(_clamp(sp.get("denies"), 0, 32767))
            gpm.append(_clamp(sp.get("gold_per_min"), 0, 32767))
            xpm.append(_clamp(sp.get("xp_per_min"), 0, 32767))
            networth.append(max(0, int(sp.get("net_worth") or 0)))
            levels.append(_clamp(sp.get("level"), 1, 30, default=1))
            hero_damage.append(_clamp(sp.get("hero_damage"), 0, 2_000_000_000))
            tower_damage.append(_clamp(sp.get("tower_damage"), 0, 2_000_000_000))
            hero_healing.append(_clamp(sp.get("hero_healing"), 0, 2_000_000_000))
            final_items.append(
                [
                    int(sp.get("item_0") or 0),
                    int(sp.get("item_1") or 0),
                    int(sp.get("item_2") or 0),
                    int(sp.get("item_3") or 0),
                    int(sp.get("item_4") or 0),
                    int(sp.get("item_5") or 0),
                    int(sp.get("item_neutral") or 0),
                ]
            )
        else:
            hero_id_int = _clamp(p.get("heroId"), 1, 32767)
            player_slots.append(_clamp(p.get("playerSlot"), 0, 255))
            is_radiant.append(bool(p["isRadiant"]))
            hero_ids.append(hero_id_int)
            positions.append(POSITION_TO_INT[p["position"]])
            variant.append(_clamp(p.get("variant"), -128, 127, default=0))
            kills.append(_clamp(p.get("kills"), 0, 32767))
            deaths.append(_clamp(p.get("deaths"), 0, 32767))
            assists.append(_clamp(p.get("assists"), 0, 32767))
            last_hits.append(_clamp(p.get("numLastHits"), 0, 32767))
            denies.append(_clamp(p.get("numDenies"), 0, 32767))
            gpm.append(_clamp(p.get("goldPerMinute"), 0, 32767))
            xpm.append(_clamp(p.get("experiencePerMinute"), 0, 32767))
            networth.append(max(0, int(p.get("networth") or 0)))
            levels.append(_clamp(p.get("level"), 1, 30, default=1))
            hero_damage.append(_clamp(p.get("heroDamage"), 0, 2_000_000_000))
            tower_damage.append(_clamp(p.get("towerDamage"), 0, 2_000_000_000))
            hero_healing.append(_clamp(p.get("heroHealing"), 0, 2_000_000_000))
            final_items.append(
                [
                    int(p.get("item0Id") or 0),
                    int(p.get("item1Id") or 0),
                    int(p.get("item2Id") or 0),
                    int(p.get("item3Id") or 0),
                    int(p.get("item4Id") or 0),
                    int(p.get("item5Id") or 0),
                    int(p.get("neutral0Id") or 0),
                ]
            )

        hero_damage_received.append(_extract_hero_damage_received(p))

        raw_purchases_src, raw_abilities_src, infer_levels, _err = _extract_player_timelines(
            p, require_abilities=(sp is None)
        )
        assert raw_purchases_src is not None
        merged_purchases = _merge_opendota_missing_key_purchases(raw_purchases_src, sp, od_p, vocab)
        raw_purchases = sorted(merged_purchases, key=lambda ev: int(ev.get("time") or 0))
        p_ids: list[int] = []
        p_times: list[int] = []
        for ev in raw_purchases:
            if ev.get("itemId") is None:
                continue
            p_ids.append(int(ev["itemId"]))
            p_times.append(_clamp(ev.get("time"), -3600, 32000))
        purchase_item_ids.append(p_ids)
        purchase_times.append(p_times)

        k_ids, k_times = extract_key_item_purchases(raw_purchases, vocab, deduplicate=True)
        key_item_ids.append(k_ids)
        key_item_times.append(k_times)

        if sp is not None:
            a_ids, a_times, a_levels, a_ranks, a_talents = _align_steam_ability_upgrades(
                sp["ability_upgrades"],
                raw_abilities_src,
                hero_id=hero_id_int,
                vocab=vocab,
                pre_game_duration=pre_game_dur,
            )
        else:
            assert raw_abilities_src is not None
            if infer_levels:
                # Python's Timsort is stable and preserves STRATZ order when two skills share the same second.
                raw_abilities = sorted(raw_abilities_src, key=lambda ev: int(ev.get("time") or 0))
            else:
                raw_abilities = sorted(
                    raw_abilities_src,
                    key=lambda ev: (int(ev.get("levelObtained") or 0), int(ev.get("time") or 0)),
                )

            a_ids = []
            a_times = []
            a_levels = []
            a_ranks = []
            a_talents = []
            rank_counts: dict[int, int] = {}
            skill_idx = 0
            talent_idx = 0
            last_skill_lvl = 0
            for ev in raw_abilities:
                if ev.get("abilityId") is None:
                    continue
                aid = int(ev["abilityId"])
                if aid <= 0:
                    continue
                canon_aid = ab_aliases.get(aid, aid)
                is_tal = aid != ATTRIBUTE_BONUS_ABILITY_ID and (
                    bool(ev.get("isTalent")) or aid in talent_id_set
                )
                raw_lvl = ev.get("levelObtained")
                rank, inferred_lvl, skill_idx, talent_idx, last_skill_lvl = (
                    _resolve_upgrade_rank_and_level(
                        hero_id=hero_id_int,
                        aid=aid,
                        canon_aid=canon_aid,
                        is_tal=is_tal,
                        raw_lvl=raw_lvl,
                        ab_by_id=ab_by_id,
                        rank_counts=rank_counts,
                        skill_idx=skill_idx,
                        talent_idx=talent_idx,
                        last_skill_lvl=last_skill_lvl,
                    )
                )
                a_ids.append(aid)
                a_times.append(_clamp(ev.get("time"), -3600, 32000))
                a_levels.append(_clamp(inferred_lvl, 0, 30))
                a_ranks.append(_clamp(rank, 1, 10))
                a_talents.append(is_tal)

        ability_learn_ids.append(a_ids)
        ability_learn_times.append(a_times)
        ability_learn_levels.append(a_levels)
        ability_learn_ranks.append(a_ranks)
        ability_learn_is_talent.append(a_talents)

    start_datetime = (
        int(steam_match.get("start_time") or match.get("startDateTime") or 0)
        if steam_match is not None
        else int(match.get("startDateTime") or 0)
    )

    raw_bracket = match.get("bracket")
    bracket_val = _clamp(int(raw_bracket), 0, 127) if raw_bracket is not None else 0

    record: dict[str, Any] = {
        "match_id": int(match["id"]),
        "start_datetime": start_datetime,
        "duration_seconds": duration,
        "radiant_win": did_radiant_win,
        "game_version_id": int(active_gv_id),
        "game_version_name": str(active_gv_name),
        "game_mode": game_mode,
        "lobby_type": lobby_type,
        "bracket": bracket_val,
        "rank": int(match["rank"]) if match.get("rank") is not None else None,
        "average_rank": (
            int(match["averageRank"]) if match.get("averageRank") is not None else None
        ),
        "actual_rank": (int(match["actualRank"]) if match.get("actualRank") is not None else None),
        "league_id": int(league_id) if league_id is not None else None,
        "is_pro": bool(is_pro),
        "source": str(source),
        "top_lane_outcome": str(match["topLaneOutcome"]) if match.get("topLaneOutcome") else None,
        "mid_lane_outcome": str(match["midLaneOutcome"]) if match.get("midLaneOutcome") else None,
        "bottom_lane_outcome": (
            str(match["bottomLaneOutcome"]) if match.get("bottomLaneOutcome") else None
        ),
        "radiant_gold_lead_10m": _extract_lead_at_10m(match.get("radiantNetworthLeads")),
        "radiant_xp_lead_10m": _extract_lead_at_10m(match.get("radiantExperienceLeads")),
        "player_slots": player_slots,
        "is_radiant": is_radiant,
        "hero_ids": hero_ids,
        "positions": positions,
        "variant": variant,
        "kills": kills,
        "deaths": deaths,
        "assists": assists,
        "last_hits": last_hits,
        "denies": denies,
        "gpm": gpm,
        "xpm": xpm,
        "networth": networth,
        "levels": levels,
        "hero_damage": hero_damage,
        "tower_damage": tower_damage,
        "hero_healing": hero_healing,
        "hero_damage_received": hero_damage_received,
        "final_items": final_items,
        "purchase_item_ids": purchase_item_ids,
        "purchase_times": purchase_times,
        "key_item_ids": key_item_ids,
        "key_item_times": key_item_times,
        "ability_learn_ids": ability_learn_ids,
        "ability_learn_times": ability_learn_times,
        "ability_learn_levels": ability_learn_levels,
        "ability_learn_ranks": ability_learn_ranks,
        "ability_learn_is_talent": ability_learn_is_talent,
    }

    return ValidationResult(
        valid=True,
        record=record,
        player_steam_ids=sorted(bfs_player_ids_set),
    )


_TRUSTED_IMMORTAL_LIVE_SOURCES: frozenset[str] = frozenset(
    {"steam_live_ranked", "opendota_live_ranked"}
)
_OPENDOTA_LANE_STOMP_HIGH: float = 0.595
_OPENDOTA_LANE_WIN_HIGH: float = 0.525
_OPENDOTA_LANE_WIN_LOW: float = 0.475
_OPENDOTA_LANE_STOMP_LOW: float = 0.410


def _od_series_at_10m(series: Any) -> int | None:
    """Return value at minute 10 (index 10) of an OpenDota per-minute array."""
    if not isinstance(series, list) or len(series) <= 10:
        return None
    raw = series[10]
    if raw is None:
        return None
    try:
        return _clamp(int(raw), -2_000_000_000, 2_000_000_000)
    except (TypeError, ValueError):
        return None


def _extract_opendota_hero_damage_received(player: dict[str, Any]) -> int:
    """Sum enemy-hero damage taken from OpenDota damage_taken dict (npc_dota_hero_* keys)."""
    dt = player.get("damage_taken")
    if not isinstance(dt, dict):
        return MISSING_STAT_SENTINEL
    total = 0
    for src_key, raw_val in dt.items():
        if isinstance(src_key, str) and src_key.startswith("npc_dota_hero_"):
            try:
                total += max(0, int(raw_val or 0))
            except (TypeError, ValueError):
                continue
    return _clamp(total, 0, 2_000_000_000)


def infer_opendota_team_positions(team_players: list[dict[str, Any]]) -> dict[int, int]:
    """Assign unique Pos 1..5 to a 5-player team using OpenDota lane_role + farm priority."""
    if len(team_players) != 5:
        return {}

    farm_scores: list[float] = []
    for p in team_players:
        lh10 = _od_series_at_10m(p.get("lh_t"))
        g10 = _od_series_at_10m(p.get("gold_t"))
        lh_val = float(lh10) if lh10 is not None else float(p.get("last_hits") or 0) * 0.25
        g_val = float(g10) if g10 is not None else float(p.get("gold_per_min") or 0) * 10.0
        nw_val = float(p.get("net_worth") or p.get("total_gold") or 0)
        wards = float(p.get("obs_placed") or 0) + 0.5 * float(p.get("sen_placed") or 0)
        farm_scores.append(lh_val * 2.0 + g_val * 0.025 + nw_val * 0.002 - wards * 2.5)

    lo = min(farm_scores)
    hi = max(farm_scores)
    span = hi - lo if hi > lo else 1.0
    farm_norms = [(s - lo) / span for s in farm_scores]

    weights: list[dict[int, float]] = []
    for p, fnorm in zip(team_players, farm_norms, strict=True):
        lrole = int(p.get("lane_role") or 0)
        is_roam = bool(p.get("is_roaming"))
        row = {
            1: 1.2 * fnorm,
            2: 1.1 * fnorm,
            3: 1.0 * fnorm,
            4: 1.2 * (1.0 - fnorm),
            5: 1.3 * (1.0 - fnorm),
        }
        if lrole == 1:
            row[1] += 4.0 + 2.5 * fnorm
            row[5] += 4.0 + 2.5 * (1.0 - fnorm)
        elif lrole == 2:
            row[2] += 5.5 + 1.0 * fnorm
        elif lrole == 3:
            row[3] += 4.0 + 2.5 * fnorm
            row[4] += 4.0 + 2.5 * (1.0 - fnorm)
        elif lrole == 4:
            row[4] += 1.5
            row[5] += 0.8
            row[1] -= 1.2
            row[2] -= 1.5

        if is_roam:
            row[4] += 1.8
            row[5] += 0.9
            row[1] -= 1.5
            row[2] -= 1.5
            row[3] -= 0.8
        weights.append(row)

    best_score = float("-inf")
    best_perm: tuple[int, ...] = (1, 2, 3, 4, 5)
    for perm in permutations((1, 2, 3, 4, 5)):
        total = sum(weights[i][perm[i]] for i in range(5))
        if total > best_score:
            best_score = total
            best_perm = perm

    return {int(team_players[i]["player_slot"]): best_perm[i] for i in range(5)}


def compute_opendota_lane_outcomes(
    players: list[dict[str, Any]],
) -> tuple[str | None, str | None, str | None]:
    """Compute (top, mid, bottom) lane outcome labels from OpenDota @10m gold+XP shares."""
    results: list[str | None] = []
    # OpenDota lane IDs: 3 = Top, 2 = Mid, 1 = Bottom
    for lane_id in (3, 2, 1):
        rad_sum = 0
        dire_sum = 0
        rad_cnt = 0
        dire_cnt = 0
        for p in players:
            if int(p.get("lane") or 0) != lane_id:
                continue
            g10 = _od_series_at_10m(p.get("gold_t"))
            x10 = _od_series_at_10m(p.get("xp_t"))
            if g10 is None or x10 is None:
                continue
            score = max(0, g10) + max(0, x10)
            if int(p.get("player_slot") or 0) < 128:
                rad_sum += score
                rad_cnt += 1
            else:
                dire_sum += score
                dire_cnt += 1
        total = rad_sum + dire_sum
        if rad_cnt == 0 or dire_cnt == 0 or total <= 0:
            results.append(None)
            continue
        share = rad_sum / total
        if share >= _OPENDOTA_LANE_STOMP_HIGH:
            results.append("RADIANT_STOMP")
        elif share >= _OPENDOTA_LANE_WIN_HIGH:
            results.append("RADIANT_VICTORY")
        elif share > _OPENDOTA_LANE_WIN_LOW:
            results.append("TIE")
        elif share > _OPENDOTA_LANE_STOMP_LOW:
            results.append("DIRE_VICTORY")
        else:
            results.append("DIRE_STOMP")
    return results[0], results[1], results[2]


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


_OPENDOTA_UNPARSED_RETRY_MAX_AGE_SECONDS: int = 2 * 3600


def _has_immortal_opendota_ranks(players: list[dict[str, Any]], source: str) -> bool:
    known_ranks: list[int] = []
    for p in players:
        rt = p.get("rank_tier")
        if rt is not None:
            try:
                rt_int = int(rt)
            except (TypeError, ValueError):
                rt_int = 0
            if rt_int > 0:
                known_ranks.append(rt_int)
    if len(known_ranks) >= 5:
        immortal_cnt = sum(1 for r in known_ranks if r >= IMMORTAL_BRACKET * 10)
        avg_rt = sum(known_ranks) / len(known_ranks)
        return immortal_cnt >= 5 or avg_rt >= 77.5
    return len(known_ranks) == 0 and source in _TRUSTED_IMMORTAL_LIVE_SOURCES


def prevalidate_opendota_match(
    od_match: dict[str, Any] | None,
    *,
    source: str,
    min_start_datetime: int = 0,
    max_start_datetime: int | None = None,
    now_ts: float | None = None,
) -> ValidationResult:
    """Validate an OpenDota /matches/{id} payload before Steam enrichment and transformation."""
    if od_match is None or not isinstance(od_match, dict):
        return ValidationResult(valid=False, retryable=True, reason="not_found")

    start_time = int(od_match.get("start_time") or 0)
    if od_match.get("version") is None:
        league_id = _parse_league_id(od_match.get("leagueid"))
        current = time.time() if now_ts is None else float(now_ts)
        end_time = start_time + int(od_match.get("duration") or 0)
        if (
            league_id is None
            and start_time > 0
            and current >= end_time
            and (current - end_time) > _OPENDOTA_UNPARSED_RETRY_MAX_AGE_SECONDS
        ):
            return ValidationResult(valid=False, retryable=False, reason="unparsed_stale")
        return ValidationResult(valid=False, retryable=True, reason="unparsed")
    if min_start_datetime > 0 and start_time < int(min_start_datetime):
        return ValidationResult(valid=False, retryable=False, reason="before_patch_start")
    if max_start_datetime is not None and start_time >= int(max_start_datetime):
        return ValidationResult(valid=False, retryable=False, reason="after_patch_end")

    duration = od_match.get("duration")
    if duration is None or int(duration) < MIN_DURATION_SECONDS:
        return ValidationResult(valid=False, retryable=False, reason="short_duration")

    if od_match.get("radiant_win") is None:
        return ValidationResult(valid=False, retryable=False, reason="missing_outcome")

    raw_gm = od_match.get("game_mode")
    raw_lt = od_match.get("lobby_type")
    game_mode = STEAM_GAME_MODE_TO_NAME.get(int(raw_gm), "") if raw_gm is not None else ""
    lobby_type = STEAM_LOBBY_TYPE_TO_NAME.get(int(raw_lt), "") if raw_lt is not None else ""
    league_id = _parse_league_id(od_match.get("leagueid"))
    is_pro = (league_id is not None) and (game_mode == PRO_GAME_MODE)

    if not is_pro and not (lobby_type == "RANKED" and game_mode in VALID_PUB_GAME_MODES):
        return ValidationResult(valid=False, retryable=False, reason="invalid_mode_or_lobby")

    players = od_match.get("players")
    if not isinstance(players, list) or len(players) != 10:
        return ValidationResult(valid=False, retryable=False, reason="invalid_player_count")

    rad_players = [
        p for p in players if isinstance(p, dict) and int(p.get("player_slot") or 0) < 128
    ]
    dire_players = [
        p for p in players if isinstance(p, dict) and int(p.get("player_slot") or 0) >= 128
    ]
    if len(rad_players) != 5 or len(dire_players) != 5:
        return ValidationResult(valid=False, retryable=False, reason="invalid_team_split")

    for p in players:
        if p.get("leaver_status") not in (None, *STEAM_ALLOWED_LEAVER_STATUSES):
            return ValidationResult(valid=False, retryable=False, reason="leaver_detected")
        hero_id = p.get("hero_id")
        if hero_id is None or int(hero_id) <= 0:
            return ValidationResult(valid=False, retryable=False, reason="invalid_hero")
        plog = p.get("purchase_log")
        if not isinstance(plog, list) or not plog:
            return ValidationResult(valid=False, retryable=False, reason="empty_purchase_events")

    if not is_pro and not _has_immortal_opendota_ranks(players, source):
        return ValidationResult(valid=False, retryable=False, reason="wrong_bracket")

    return ValidationResult(valid=True)


def validate_and_transform_opendota_match(
    od_match: dict[str, Any] | None,
    *,
    active_gv_id: int,
    active_gv_name: str,
    source: str,
    vocab: dict[str, Any],
    steam_match: dict[str, Any] | None = None,
    min_start_datetime: int = 0,
    max_start_datetime: int | None = None,
    now_ts: float | None = None,
) -> ValidationResult:
    """Validate and transform an OpenDota (+ optional Steam) match into a v2 Parquet row."""
    pre = prevalidate_opendota_match(
        od_match,
        source=source,
        min_start_datetime=min_start_datetime,
        max_start_datetime=max_start_datetime,
        now_ts=now_ts,
    )
    if not pre.valid or od_match is None:
        return pre

    match_id = int(od_match["match_id"])
    players = od_match["players"]
    duration = int(od_match["duration"])
    did_radiant_win = bool(od_match["radiant_win"])
    game_mode = STEAM_GAME_MODE_TO_NAME.get(int(od_match["game_mode"]), "")
    lobby_type = STEAM_LOBBY_TYPE_TO_NAME.get(int(od_match["lobby_type"]), "")
    league_id = _parse_league_id(od_match.get("leagueid"))
    is_pro = (league_id is not None) and (game_mode == PRO_GAME_MODE)

    steam_by_slot: dict[int, dict[str, Any]] = {}
    if steam_match is not None:
        steam_mid = steam_match.get("match_id")
        if steam_mid is None or int(steam_mid) != match_id:
            return ValidationResult(valid=False, retryable=False, reason="steam_opendota_mismatch")
        steam_players = steam_match.get("players")
        if not isinstance(steam_players, list) or len(steam_players) != 10:
            return ValidationResult(valid=False, retryable=False, reason="steam_opendota_mismatch")
        for sp in steam_players:
            if not isinstance(sp, dict) or sp.get("player_slot") is None:
                return ValidationResult(
                    valid=False, retryable=False, reason="steam_opendota_mismatch"
                )
            steam_by_slot[int(sp["player_slot"])] = sp
        for p in players:
            slot = int(p["player_slot"])
            sp = steam_by_slot.get(slot)
            if sp is None or int(sp.get("hero_id") or 0) != int(p["hero_id"]):
                return ValidationResult(
                    valid=False, retryable=False, reason="steam_opendota_mismatch"
                )
            if sp.get("leaver_status") not in (None, *STEAM_ALLOWED_LEAVER_STATUSES):
                return ValidationResult(valid=False, retryable=False, reason="leaver_detected")
        if steam_match.get("duration") is not None:
            duration = int(steam_match["duration"])
            if duration < MIN_DURATION_SECONDS:
                return ValidationResult(valid=False, retryable=False, reason="short_duration")
        if steam_match.get("radiant_win") is not None:
            did_radiant_win = bool(steam_match["radiant_win"])
        if steam_match.get("game_mode") is not None:
            game_mode = STEAM_GAME_MODE_TO_NAME.get(int(steam_match["game_mode"]), game_mode)
        if steam_match.get("lobby_type") is not None:
            lobby_type = STEAM_LOBBY_TYPE_TO_NAME.get(int(steam_match["lobby_type"]), lobby_type)
        steam_league = _parse_league_id(steam_match.get("leagueid"))
        if steam_league is not None:
            league_id = steam_league

    is_pro = (league_id is not None) and (game_mode == PRO_GAME_MODE)
    if not is_pro:
        if not (lobby_type == "RANKED" and game_mode in VALID_PUB_GAME_MODES):
            return ValidationResult(valid=False, retryable=False, reason="invalid_mode_or_lobby")
        if not _has_immortal_opendota_ranks(players, source):
            return ValidationResult(valid=False, retryable=False, reason="wrong_bracket")

    rad_players = [p for p in players if int(p["player_slot"]) < 128]
    dire_players = [p for p in players if int(p["player_slot"]) >= 128]
    rad_pos_map = infer_opendota_team_positions(rad_players)
    dire_pos_map = infer_opendota_team_positions(dire_players)
    pos_by_slot = {**rad_pos_map, **dire_pos_map}
    if len(rad_pos_map) != 5 or len(dire_pos_map) != 5:
        return ValidationResult(valid=False, retryable=False, reason="duplicate_positions")

    rad_sorted = sorted(rad_players, key=lambda p: pos_by_slot[int(p["player_slot"])])
    dire_sorted = sorted(dire_players, key=lambda p: pos_by_slot[int(p["player_slot"])])
    ordered = rad_sorted + dire_sorted

    short_to_canon = _build_item_short_to_id_map(vocab)
    abilities_sec = vocab.get("abilities") or {}
    ab_by_id = abilities_sec.get("by_id") or {}
    talent_id_set = {int(x) for x in (abilities_sec.get("talent_ids") or [])}
    ab_aliases = {int(k): int(v) for k, v in (abilities_sec.get("aliases") or {}).items()}
    pre_game_dur = int(steam_match.get("pre_game_duration") or 90) if steam_match else 90

    player_slots: list[int] = []
    is_radiant: list[bool] = []
    hero_ids: list[int] = []
    positions: list[int] = []
    variant: list[int] = []
    kills: list[int] = []
    deaths: list[int] = []
    assists: list[int] = []
    last_hits: list[int] = []
    denies: list[int] = []
    gpm: list[int] = []
    xpm: list[int] = []
    networth: list[int] = []
    levels: list[int] = []
    hero_damage: list[int] = []
    tower_damage: list[int] = []
    hero_healing: list[int] = []
    hero_damage_received: list[int] = []
    final_items: list[list[int]] = []
    purchase_item_ids: list[list[int]] = []
    purchase_times: list[list[int]] = []
    key_item_ids: list[list[int]] = []
    key_item_times: list[list[int]] = []
    ability_learn_ids: list[list[int]] = []
    ability_learn_times: list[list[int]] = []
    ability_learn_levels: list[list[int]] = []
    ability_learn_ranks: list[list[int]] = []
    ability_learn_is_talent: list[list[bool]] = []
    bfs_player_ids_set: set[int] = set()

    for p in ordered:
        pslot = _clamp(p.get("player_slot"), 0, 255)
        sp = steam_by_slot.get(pslot)
        for raw_aid in (p.get("account_id"), sp.get("account_id") if sp else None):
            if raw_aid is not None:
                try:
                    aid_int = int(raw_aid)
                except (TypeError, ValueError):
                    aid_int = 0
                if 0 < aid_int != STEAM_ANONYMOUS_ACCOUNT_ID:
                    bfs_player_ids_set.add(aid_int)

        src = sp if sp is not None else p
        hero_id_int = _clamp(src.get("hero_id"), 1, 32767)
        player_slots.append(pslot)
        is_radiant.append(pslot < 128)
        hero_ids.append(hero_id_int)
        positions.append(pos_by_slot[pslot])
        raw_var = (
            src.get("hero_variant")
            if src.get("hero_variant") is not None
            else p.get("hero_variant")
        )
        variant.append(_clamp(raw_var, -128, 127, default=0))
        kills.append(_clamp(src.get("kills"), 0, 32767))
        deaths.append(_clamp(src.get("deaths"), 0, 32767))
        assists.append(_clamp(src.get("assists"), 0, 32767))
        last_hits.append(_clamp(src.get("last_hits"), 0, 32767))
        denies.append(_clamp(src.get("denies"), 0, 32767))
        gpm.append(_clamp(src.get("gold_per_min"), 0, 32767))
        xpm.append(_clamp(src.get("xp_per_min"), 0, 32767))
        networth.append(max(0, int(src.get("net_worth") or p.get("net_worth") or 0)))
        levels.append(_clamp(src.get("level"), 1, 30, default=1))
        hero_damage.append(_clamp(src.get("hero_damage"), 0, 2_000_000_000))
        tower_damage.append(_clamp(src.get("tower_damage"), 0, 2_000_000_000))
        hero_healing.append(_clamp(src.get("hero_healing"), 0, 2_000_000_000))
        hero_damage_received.append(_extract_opendota_hero_damage_received(p))
        final_items.append(
            [
                int(src.get("item_0") or 0),
                int(src.get("item_1") or 0),
                int(src.get("item_2") or 0),
                int(src.get("item_3") or 0),
                int(src.get("item_4") or 0),
                int(src.get("item_5") or 0),
                int(src.get("item_neutral") or 0),
            ]
        )

        od_purchases = sorted(
            _extract_opendota_purchase_events(p, short_to_canon),
            key=lambda ev: int(ev.get("time") or 0),
        )
        p_ids = [int(ev["itemId"]) for ev in od_purchases]
        p_times = [_clamp(ev.get("time"), -3600, 32000) for ev in od_purchases]
        purchase_item_ids.append(p_ids)
        purchase_times.append(p_times)

        k_ids, k_times = extract_key_item_purchases(od_purchases, vocab, deduplicate=True)
        key_item_ids.append(k_ids)
        key_item_times.append(k_times)

        steam_upgrades = sp.get("ability_upgrades") if isinstance(sp, dict) else None
        if isinstance(steam_upgrades, list) and any(
            isinstance(ev, dict) and ev.get("ability") and int(ev["ability"]) > 0
            for ev in steam_upgrades
        ):
            a_ids, a_times, a_levels, a_ranks, a_talents = _align_steam_ability_upgrades(
                steam_upgrades,
                None,
                hero_id=hero_id_int,
                vocab=vocab,
                pre_game_duration=pre_game_dur,
            )
        else:
            raw_arr = p.get("ability_upgrades_arr")
            if not isinstance(raw_arr, list) or not raw_arr:
                return ValidationResult(valid=False, retryable=False, reason="empty_ability_events")
            a_ids = []
            a_times = []
            a_levels = []
            a_ranks = []
            a_talents = []
            rank_counts: dict[int, int] = {}
            skill_idx = 0
            talent_idx = 0
            last_skill_lvl = 0
            for raw_aid in raw_arr:
                if raw_aid is None:
                    continue
                aid = int(raw_aid)
                if aid <= 0:
                    continue
                canon_aid = ab_aliases.get(aid, aid)
                is_tal = aid != ATTRIBUTE_BONUS_ABILITY_ID and (
                    aid in talent_id_set or bool((ab_by_id.get(str(aid)) or {}).get("is_talent"))
                )
                rank, lvl, skill_idx, talent_idx, last_skill_lvl = _resolve_upgrade_rank_and_level(
                    hero_id=hero_id_int,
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
                a_times.append(0)
                a_levels.append(_clamp(lvl, 0, 30))
                a_ranks.append(_clamp(rank, 1, 10))
                a_talents.append(is_tal)

        ability_learn_ids.append(a_ids)
        ability_learn_times.append(a_times)
        ability_learn_levels.append(a_levels)
        ability_learn_ranks.append(a_ranks)
        ability_learn_is_talent.append(a_talents)

    top_out, mid_out, bot_out = compute_opendota_lane_outcomes(players)
    known_ranks = [
        int(p["rank_tier"])
        for p in players
        if p.get("rank_tier") is not None and int(p.get("rank_tier") or 0) > 0
    ]
    avg_rank = round(sum(known_ranks) / len(known_ranks)) if known_ranks else None
    start_datetime = (
        int(steam_match.get("start_time") or od_match.get("start_time") or 0)
        if steam_match is not None
        else int(od_match.get("start_time") or 0)
    )

    record: dict[str, Any] = {
        "match_id": match_id,
        "start_datetime": start_datetime,
        "duration_seconds": duration,
        "radiant_win": did_radiant_win,
        "game_version_id": int(active_gv_id),
        "game_version_name": str(active_gv_name),
        "game_mode": game_mode,
        "lobby_type": lobby_type,
        "bracket": IMMORTAL_BRACKET
        if not is_pro
        else (IMMORTAL_BRACKET if (avg_rank or 0) >= IMMORTAL_BRACKET * 10 else 0),
        "rank": avg_rank,
        "average_rank": avg_rank,
        "actual_rank": avg_rank,
        "league_id": int(league_id) if league_id is not None else None,
        "is_pro": bool(is_pro),
        "source": str(source),
        "top_lane_outcome": top_out,
        "mid_lane_outcome": mid_out,
        "bottom_lane_outcome": bot_out,
        "radiant_gold_lead_10m": _od_series_at_10m(od_match.get("radiant_gold_adv")),
        "radiant_xp_lead_10m": _od_series_at_10m(od_match.get("radiant_xp_adv")),
        "player_slots": player_slots,
        "is_radiant": is_radiant,
        "hero_ids": hero_ids,
        "positions": positions,
        "variant": variant,
        "kills": kills,
        "deaths": deaths,
        "assists": assists,
        "last_hits": last_hits,
        "denies": denies,
        "gpm": gpm,
        "xpm": xpm,
        "networth": networth,
        "levels": levels,
        "hero_damage": hero_damage,
        "tower_damage": tower_damage,
        "hero_healing": hero_healing,
        "hero_damage_received": hero_damage_received,
        "final_items": final_items,
        "purchase_item_ids": purchase_item_ids,
        "purchase_times": purchase_times,
        "key_item_ids": key_item_ids,
        "key_item_times": key_item_times,
        "ability_learn_ids": ability_learn_ids,
        "ability_learn_times": ability_learn_times,
        "ability_learn_levels": ability_learn_levels,
        "ability_learn_ranks": ability_learn_ranks,
        "ability_learn_is_talent": ability_learn_is_talent,
    }

    return ValidationResult(
        valid=True,
        record=record,
        player_steam_ids=sorted(bfs_player_ids_set),
    )
