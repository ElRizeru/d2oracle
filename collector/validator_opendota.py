"""OpenDota (+ optional Steam) match validation and canonical Parquet transformation."""

from __future__ import annotations

import time
from itertools import permutations
from typing import Any

from collector.validator_common import (
    ValidationResult,
    _align_steam_ability_upgrades,
    _clamp,
    _extract_opendota_purchase_events,
    _get_vocab_lookup,
    _parse_league_id,
    _resolve_upgrade_rank_and_level,
)
from shared.constants import (
    ATTRIBUTE_BONUS_ABILITY_ID,
    IMMORTAL_BRACKET,
    MIN_DURATION_SECONDS,
    MISSING_STAT_SENTINEL,
    PRO_GAME_MODE,
    STEAM_ALLOWED_LEAVER_STATUSES,
    STEAM_ANONYMOUS_ACCOUNT_ID,
    STEAM_GAME_MODE_TO_NAME,
    STEAM_LOBBY_TYPE_TO_NAME,
    VALID_PUB_GAME_MODES,
)
from shared.vocab import extract_key_item_purchases

_TRUSTED_IMMORTAL_LIVE_SOURCES: frozenset[str] = frozenset(
    {"steam_live_ranked", "opendota_live_ranked"}
)
_OPENDOTA_LANE_STOMP_HIGH: float = 0.595
_OPENDOTA_LANE_WIN_HIGH: float = 0.525
_OPENDOTA_LANE_WIN_LOW: float = 0.475
_OPENDOTA_LANE_STOMP_LOW: float = 0.410
_OPENDOTA_UNPARSED_RETRY_MAX_AGE_SECONDS: int = 2 * 3600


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


def _extract_known_ranks(players: list[dict[str, Any]]) -> list[int]:
    known_ranks: list[int] = []
    for p in players:
        if not isinstance(p, dict):
            continue
        rt = p.get("rank_tier")
        if rt is None or isinstance(rt, bool):
            continue
        try:
            rt_int = int(rt)
        except (TypeError, ValueError):
            continue
        if rt_int > 0:
            known_ranks.append(rt_int)
    return known_ranks


def _has_immortal_opendota_ranks(players: list[dict[str, Any]], source: str) -> bool:
    known_ranks = _extract_known_ranks(players)
    if len(known_ranks) >= 5:
        immortal_cnt = sum(1 for r in known_ranks if r >= IMMORTAL_BRACKET * 10)
        avg_rt = sum(known_ranks) / len(known_ranks)
        return immortal_cnt >= 5 or avg_rt >= 77.5
    if source in _TRUSTED_IMMORTAL_LIVE_SOURCES:
        return len(known_ranks) == 0 or (
            all(r >= 75 for r in known_ranks) and (sum(known_ranks) / len(known_ranks)) >= 77.5
        )
    return False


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

    lookup = _get_vocab_lookup(vocab)
    short_to_canon = lookup.item_short_to_canon
    ab_by_id = lookup.ab_by_id
    talent_id_set = lookup.talent_ids
    ab_aliases = lookup.ab_aliases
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
            if not a_ids:
                return ValidationResult(valid=False, retryable=False, reason="empty_ability_events")

        ability_learn_ids.append(a_ids)
        ability_learn_times.append(a_times)
        ability_learn_levels.append(a_levels)
        ability_learn_ranks.append(a_ranks)
        ability_learn_is_talent.append(a_talents)

    top_out, mid_out, bot_out = compute_opendota_lane_outcomes(players)
    known_ranks = _extract_known_ranks(players)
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
