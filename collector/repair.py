"""Resumable repair of historical HF Parquet shards missing items or Bex stats via STRATZ + OpenDota."""

from __future__ import annotations

import argparse
import asyncio
import gc
import logging
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from collector.clients.hf_storage import HFDatasetStorage
from collector.clients.opendota import OpenDotaClient, OpenDotaTransientError
from collector.clients.stratz import (
    StratzBatchFallbackError,
    StratzClient,
    StratzGraphQLError,
    StratzTransientError,
)
from collector.config import CollectorSettings
from collector.db import CollectorDB
from collector.parquet_writer import DEFAULT_PARQUET_CHUNK_SIZE
from collector.patch_manager import ActivePatchContext, PatchManager
from collector.rate_limit import (
    QuotaExhaustedError,
    build_opendota_rate_limiter,
    build_stratz_rate_limiter,
)
from collector.validator import (
    _extract_hero_damage_received,
    _extract_lead_at_10m,
    _extract_player_timelines,
)
from collector.validator_common import (
    _build_item_short_to_id_map,
    _clamp,
    _extract_opendota_purchase_events,
)
from collector.validator_opendota import (
    _extract_opendota_hero_damage_received,
    _od_series_at_10m,
)
from shared.constants import (
    BEX_HERO_ID,
    MISSING_STAT_SENTINEL,
    NON_PURCHASABLE_FINAL_SHORT_NAMES,
    PARQUET_ARROW_SCHEMA,
)
from shared.vocab import extract_key_item_purchases

logger = logging.getLogger("d2oracle.repair")

STRATZ_REPAIR_BATCH_SIZE: int = 20
_DEFECT_CHECK_COLUMNS: tuple[str, ...] = (
    "match_id",
    "hero_ids",
    "final_items",
    "key_item_ids",
    "hero_damage_received",
)


@dataclass(slots=True)
class RepairStepResult:
    """Summary of one bounded historical shard repair slice."""

    shards_scanned: int = 0
    shards_uploaded: int = 0
    matches_checked: int = 0
    repaired_via_stratz: int = 0
    repaired_via_opendota: int = 0
    unrecoverable: int = 0


def _build_vocab_repair_tables(
    vocab: dict[str, Any],
) -> tuple[set[int], dict[int, int], set[int], dict[str, int]]:
    items_sec = vocab.get("items") or {}
    by_id = items_sec.get("by_id") or {}
    valid_ids = {int(k) for k in by_id}
    aliases = {int(k): int(v) for k, v in (items_sec.get("aliases") or {}).items()}
    non_purch = {
        int(k)
        for k, meta in by_id.items()
        if isinstance(meta, dict)
        and str(meta.get("short_name") or "") in NON_PURCHASABLE_FINAL_SHORT_NAMES
    }
    short_to_canon = _build_item_short_to_id_map(vocab)
    return valid_ids, aliases, non_purch, short_to_canon


def find_row_defects(
    row: dict[str, Any],
    *,
    valid_item_ids: set[int],
    item_aliases: dict[int, int],
    non_purchasable_ids: set[int],
) -> tuple[dict[int, set[int]], list[int]]:
    """Return (missing_key_items_by_slot, broken_bex_slots) for one Parquet match row."""
    missing_by_slot: dict[int, set[int]] = {}
    broken_bex_slots: list[int] = []

    hero_ids = row.get("hero_ids") or []
    finals_all = row.get("final_items") or []
    keys_all = row.get("key_item_ids") or []
    dmg_rec_all = row.get("hero_damage_received") or []

    for s in range(min(10, len(hero_ids), len(finals_all), len(keys_all))):
        bought = {
            item_aliases.get(int(raw_k), int(raw_k))
            for raw_k in (keys_all[s] or [])
            if raw_k is not None
        }
        missing_for_slot: set[int] = set()
        for raw_f in (finals_all[s] or [])[:6]:
            if raw_f is None or int(raw_f) <= 0:
                continue
            canon = item_aliases.get(int(raw_f), int(raw_f))
            if canon in valid_item_ids and canon not in non_purchasable_ids and canon not in bought:
                missing_for_slot.add(canon)
        if missing_for_slot:
            missing_by_slot[s] = missing_for_slot

        if (
            int(hero_ids[s]) == BEX_HERO_ID
            and s < len(dmg_rec_all)
            and dmg_rec_all[s] is not None
            and int(dmg_rec_all[s]) == 0
        ):
            broken_bex_slots.append(s)

    return missing_by_slot, broken_bex_slots


def _merge_purchase_events_into_slot(
    row: dict[str, Any],
    slot_idx: int,
    extra_events: list[dict[str, Any]],
    vocab: dict[str, Any],
) -> bool:
    if not extra_events:
        return False
    orig_ids = list(row["purchase_item_ids"][slot_idx] or [])
    orig_times = list(row["purchase_times"][slot_idx] or [])
    combined = [
        {"itemId": int(iid), "time": int(t)} for iid, t in zip(orig_ids, orig_times, strict=True)
    ]
    combined.extend(extra_events)
    combined.sort(key=lambda ev: int(ev.get("time") or 0))
    row["purchase_item_ids"][slot_idx] = [int(ev["itemId"]) for ev in combined]
    row["purchase_times"][slot_idx] = [_clamp(ev.get("time"), -3600, 32000) for ev in combined]
    k_ids, k_times = extract_key_item_purchases(combined, vocab, deduplicate=True)
    row["key_item_ids"][slot_idx] = k_ids
    row["key_item_times"][slot_idx] = k_times
    return True


def _apply_match_repair_to_row(
    row: dict[str, Any],
    match_payload: dict[str, Any] | None,
    vocab: dict[str, Any],
    *,
    is_parsed: Callable[[dict[str, Any]], bool],
    slot_key: str,
    hero_key: str,
    extract_missing_purchases: Callable[[dict[str, Any], set[int]], list[dict[str, Any]]],
    extract_damage_received: Callable[[dict[str, Any]], int],
    extract_xp10: Callable[[dict[str, Any]], int | None],
    missing_by_slot: dict[int, set[int]],
    broken_bex_slots: list[int],
) -> bool:
    if not isinstance(match_payload, dict) or not is_parsed(match_payload):
        return False
    players = match_payload.get("players")
    if not isinstance(players, list) or len(players) != 10:
        return False

    by_slot = {
        int(p[slot_key]): p for p in players if isinstance(p, dict) and p.get(slot_key) is not None
    }
    changed = False
    bex_fixed = False
    player_slots = row["player_slots"]
    hero_ids = row["hero_ids"]

    for slot_idx, missing_ids in missing_by_slot.items():
        player = by_slot.get(int(player_slots[slot_idx]))
        if player is None or int(player.get(hero_key) or 0) != int(hero_ids[slot_idx]):
            continue
        extra = extract_missing_purchases(player, missing_ids)
        if _merge_purchase_events_into_slot(row, slot_idx, extra, vocab):
            changed = True

    for slot_idx in broken_bex_slots:
        player = by_slot.get(int(player_slots[slot_idx]))
        if player is None or int(player.get(hero_key) or 0) != BEX_HERO_ID:
            continue
        dmg_rec = extract_damage_received(player)
        if dmg_rec > 0 and dmg_rec != MISSING_STAT_SENTINEL:
            row["hero_damage_received"][slot_idx] = dmg_rec
            changed = True
            bex_fixed = True

    # Upstream Bex damage bug also skews the stored @10m XP lead.
    if bex_fixed:
        xp10 = extract_xp10(match_payload)
        if xp10 is not None:
            row["radiant_xp_lead_10m"] = xp10

    return changed


def apply_stratz_repair_to_row(
    row: dict[str, Any],
    stratz_match: dict[str, Any] | None,
    vocab: dict[str, Any],
    *,
    item_aliases: dict[int, int],
    missing_by_slot: dict[int, set[int]],
    broken_bex_slots: list[int],
) -> bool:
    """Apply recovered item purchases and Bex damage/XP stats from a fresh STRATZ payload."""

    def _stratz_missing(sp: dict[str, Any], missing_ids: set[int]) -> list[dict[str, Any]]:
        raw_purchases, _abs, _inf, err = _extract_player_timelines(sp, require_abilities=False)
        if err is not None or not raw_purchases:
            return []
        extra: list[dict[str, Any]] = []
        for ev in raw_purchases:
            if not isinstance(ev, dict) or ev.get("itemId") is None:
                continue
            canon = item_aliases.get(int(ev["itemId"]), int(ev["itemId"]))
            if canon in missing_ids:
                extra.append({"itemId": canon, "time": int(ev.get("time") or 0)})
        return extra

    return _apply_match_repair_to_row(
        row,
        stratz_match,
        vocab,
        is_parsed=lambda m: m.get("parsedDateTime") is not None,
        slot_key="playerSlot",
        hero_key="heroId",
        extract_missing_purchases=_stratz_missing,
        extract_damage_received=_extract_hero_damage_received,
        extract_xp10=lambda m: _extract_lead_at_10m(m.get("radiantExperienceLeads")),
        missing_by_slot=missing_by_slot,
        broken_bex_slots=broken_bex_slots,
    )


def apply_opendota_repair_to_row(
    row: dict[str, Any],
    od_match: dict[str, Any] | None,
    vocab: dict[str, Any],
    *,
    short_to_canon: dict[str, int],
    missing_by_slot: dict[int, set[int]],
    broken_bex_slots: list[int],
) -> bool:
    """Apply recovered item purchases and Bex damage/XP stats from a parsed OpenDota payload."""
    return _apply_match_repair_to_row(
        row,
        od_match,
        vocab,
        is_parsed=lambda m: m.get("version") is not None,
        slot_key="player_slot",
        hero_key="hero_id",
        extract_missing_purchases=lambda op, missing_ids: [
            ev
            for ev in _extract_opendota_purchase_events(op, short_to_canon)
            if ev["itemId"] in missing_ids
        ],
        extract_damage_received=_extract_opendota_hero_damage_received,
        extract_xp10=lambda m: _od_series_at_10m(m.get("radiant_xp_adv")),
        missing_by_slot=missing_by_slot,
        broken_bex_slots=broken_bex_slots,
    )


def _rewrite_shard_streaming(
    src_parquet: Path,
    output_dir: Path,
    repaired_rows: dict[int, dict[str, Any]],
    *,
    chunk_size: int = DEFAULT_PARQUET_CHUNK_SIZE,
) -> tuple[Path, dict[str, Any]]:
    """Stream a Parquet shard in bounded batches, replacing only repaired rows."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = output_dir / f".tmp_repair_{time.monotonic_ns()}.parquet"
    writer: pq.ParquetWriter | None = None
    n = 0
    min_match_id: int | None = None
    max_match_id: int | None = None
    min_start: int | None = None
    max_start: int | None = None

    try:
        pf = pq.ParquetFile(src_parquet)
        writer = pq.ParquetWriter(tmp_path, PARQUET_ARROW_SCHEMA, compression="zstd")
        for batch in pf.iter_batches(batch_size=max(1, int(chunk_size))):
            mids = [int(m) for m in batch.column("match_id").to_pylist()]
            if not mids:
                del batch
                continue
            has_repairs = any(mid in repaired_rows for mid in mids)
            if has_repairs:
                batch_rows = batch.to_pylist()
                for idx, row in enumerate(batch_rows):
                    mid = int(row["match_id"])
                    if mid in repaired_rows:
                        batch_rows[idx] = repaired_rows[mid]
                starts = [int(r["start_datetime"]) for r in batch_rows]
                tbl = pa.Table.from_pylist(batch_rows, schema=PARQUET_ARROW_SCHEMA)
                del batch_rows
            else:
                starts = [int(s) for s in batch.column("start_datetime").to_pylist()]
                tbl = (
                    pa.Table.from_batches([batch], schema=PARQUET_ARROW_SCHEMA)
                    if batch.schema.equals(PARQUET_ARROW_SCHEMA)
                    else pa.Table.from_batches([batch]).cast(PARQUET_ARROW_SCHEMA)
                )

            n += len(mids)
            b_min_mid, b_max_mid = min(mids), max(mids)
            b_min_st, b_max_st = min(starts), max(starts)
            min_match_id = b_min_mid if min_match_id is None else min(min_match_id, b_min_mid)
            max_match_id = b_max_mid if max_match_id is None else max(max_match_id, b_max_mid)
            min_start = b_min_st if min_start is None else min(min_start, b_min_st)
            max_start = b_max_st if max_start is None else max(max_start, b_max_st)

            try:
                writer.write_table(tbl)
            finally:
                del tbl, batch
                pa.default_memory_pool().release_unused()

        if n == 0:
            raise ValueError("Cannot rewrite an empty Parquet shard")

        writer.close()
        writer = None
        shard_path = output_dir / f"matches_{min_match_id}_{max_match_id}_{n}.parquet"
        tmp_path.replace(shard_path)
    except BaseException:
        if writer is not None:
            writer.close()
            writer = None
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    finally:
        pa.default_memory_pool().release_unused()

    meta: dict[str, Any] = {
        "num_rows": n,
        "min_start_datetime": int(min_start or 0),
        "max_start_datetime": int(max_start or 0),
        "size_bytes": shard_path.stat().st_size,
        "created_at": datetime.now(UTC).isoformat(),
    }
    return shard_path, meta


class ShardRepairer:
    """Repairs historical HF Parquet shards using spare STRATZ + OpenDota quota."""

    def __init__(
        self,
        *,
        db: CollectorDB,
        hf_storage: HFDatasetStorage,
        opendota: OpenDotaClient,
        stratz: StratzClient | None = None,
    ) -> None:
        self.db = db
        self.hf_storage = hf_storage
        self.opendota = opendota
        self.stratz = stratz

    async def repair_step(
        self,
        ctx: ActivePatchContext,
        *,
        max_opendota_calls: int = 120,
        max_shards: int = 1,
        min_opendota_day_reserve: int = 250,
        min_stratz_day_reserve: int = 1500,
    ) -> RepairStepResult:
        """Scan newest active-patch HF shards, repair broken rows via STRATZ + OpenDota, and upload."""
        res = RepairStepResult()
        if max_shards <= 0:
            return res

        manifest = await self.hf_storage.read_latest_manifest()
        if not isinstance(manifest, dict):
            return res
        if int(manifest.get("game_version_id") or -1) != int(ctx.gv_id):
            return res

        shards = list(manifest.get("shards") or [])
        if not shards:
            return res

        repaired_shards = self.db.get_repaired_shards()
        stratz_checked_shards = self.db.get_stratz_checked_shards()
        valid_ids, aliases, non_purch, short_to_canon = _build_vocab_repair_tables(ctx.vocab)
        od_budget = max(0, int(max_opendota_calls))
        shards_attempted = 0
        stopped_early_on_quota = False

        # Process newest shards first so recent meta & Bex shards are fixed first.
        for shard_entry in reversed(shards):
            if (
                res.shards_uploaded >= max_shards
                or shards_attempted >= max_shards
                or stopped_early_on_quota
            ):
                break
            path_in_repo = str(shard_entry.get("path") or "")
            if not path_in_repo or path_in_repo in repaired_shards:
                continue

            has_stratz = self.stratz is not None and self.stratz.rate_limiter.has_spare_capacity(
                min_day_remaining=min_stratz_day_reserve, min_minute_remaining=10
            )
            has_od = od_budget > 0 and self.opendota.rate_limiter.has_spare_capacity(
                min_day_remaining=min_opendota_day_reserve, min_minute_remaining=8
            )
            if not has_stratz and not has_od:
                break
            if not has_od and path_in_repo in stratz_checked_shards:
                continue

            res.shards_scanned += 1
            try:
                with tempfile.TemporaryDirectory(prefix="d2oracle_repair_") as tmpdir:
                    tmp_path = Path(tmpdir)
                    local_parquet = await self.hf_storage.download_file(
                        path_in_repo, tmp_path / "dl"
                    )
                    pf = pq.ParquetFile(local_parquet)
                    if pf.metadata is None or pf.metadata.num_rows == 0:
                        self.db.mark_shard_repaired(path_in_repo)
                        repaired_shards.add(path_in_repo)
                        continue

                    # Pass 1: stream only the defect-check columns to identify broken match IDs.
                    defects_by_mid: dict[int, tuple[dict[int, set[int]], list[int]]] = {}
                    defect_order: list[int] = []
                    for batch in pf.iter_batches(
                        batch_size=DEFAULT_PARQUET_CHUNK_SIZE,
                        columns=list(_DEFECT_CHECK_COLUMNS),
                    ):
                        col_mids = batch.column("match_id").to_pylist()
                        col_heroes = batch.column("hero_ids").to_pylist()
                        col_finals = batch.column("final_items").to_pylist()
                        col_keys = batch.column("key_item_ids").to_pylist()
                        col_dmg = batch.column("hero_damage_received").to_pylist()
                        for mid_raw, h_ids, finals, keys, dmg_rec in zip(
                            col_mids, col_heroes, col_finals, col_keys, col_dmg, strict=True
                        ):
                            m_slots, bex_slots = find_row_defects(
                                {
                                    "hero_ids": h_ids,
                                    "final_items": finals,
                                    "key_item_ids": keys,
                                    "hero_damage_received": dmg_rec,
                                },
                                valid_item_ids=valid_ids,
                                item_aliases=aliases,
                                non_purchasable_ids=non_purch,
                            )
                            if m_slots or bex_slots:
                                mid_int = int(mid_raw)
                                if mid_int not in defects_by_mid:
                                    defects_by_mid[mid_int] = (m_slots, bex_slots)
                                    defect_order.append(mid_int)
                        del batch

                    existing_statuses = self.db.get_repaired_match_statuses(defect_order)
                    skip_statuses = (
                        {"repaired", "unrecoverable"}
                        if has_od
                        else {"repaired", "unrecoverable", "stratz_checked"}
                    )
                    waiting_stratz_checked_mids = {
                        mid
                        for mid in defect_order
                        if existing_statuses.get(mid) == "stratz_checked"
                    }
                    pending_mids = [
                        mid
                        for mid in defect_order
                        if existing_statuses.get(mid) not in skip_statuses
                    ]

                    if not pending_mids:
                        if waiting_stratz_checked_mids and not has_od:
                            self.db.mark_shard_stratz_checked(path_in_repo)
                            stratz_checked_shards.add(path_in_repo)
                            logger.info(
                                "Shard %s has only STRATZ-checked defects waiting for OpenDota; marked stratz_checked",
                                path_in_repo,
                            )
                        else:
                            self.db.mark_shard_repaired(path_in_repo)
                            repaired_shards.add(path_in_repo)
                            logger.info(
                                "Shard %s has no remaining unattempted defects; marked clean",
                                path_in_repo,
                            )
                        continue

                    shards_attempted += 1
                    slice_cap = od_budget if has_od else STRATZ_REPAIR_BATCH_SIZE * 3
                    target_mids = pending_mids[:slice_cap]
                    target_mid_set = set(target_mids)
                    remaining_after_slice = len(pending_mids) - len(target_mids)

                    # Pass 2a: materialize full row dicts ONLY for targeted match IDs.
                    target_rows: dict[int, dict[str, Any]] = {}
                    for batch in pf.iter_batches(batch_size=DEFAULT_PARQUET_CHUNK_SIZE):
                        mids_col = batch.column("match_id").to_pylist()
                        hit_indices = [
                            i for i, m in enumerate(mids_col) if int(m) in target_mid_set
                        ]
                        if hit_indices:
                            sub = batch.take(hit_indices)
                            for row_dict in sub.to_pylist():
                                target_rows[int(row_dict["match_id"])] = row_dict
                            del sub
                        del batch
                    del pf

                    repaired_mids: set[int] = set()
                    checked_mids: set[int] = set()
                    stratz_checked_mids: set[int] = set()
                    stratz_partial_mids: set[int] = set()
                    od_handled_mids: set[int] = set()
                    shard_stratz_fixed = 0
                    shard_od_fixed = 0
                    shard_unrecoverable = 0
                    processed_records: list[tuple[int, str]] = []
                    stratz_failed = False

                    if has_stratz:
                        stratz_target_mids = [
                            mid
                            for mid in target_mids
                            if existing_statuses.get(mid) != "stratz_checked"
                        ]
                        need_opendota_mids = [
                            mid
                            for mid in target_mids
                            if existing_statuses.get(mid) == "stratz_checked"
                        ]
                    else:
                        stratz_target_mids = []
                        need_opendota_mids = list(target_mids)

                    if has_stratz and stratz_target_mids:
                        assert self.stratz is not None
                        for start_i in range(0, len(stratz_target_mids), STRATZ_REPAIR_BATCH_SIZE):
                            batch_mids = stratz_target_mids[
                                start_i : start_i + STRATZ_REPAIR_BATCH_SIZE
                            ]
                            stratz_map: dict[int, dict[str, Any] | None] = {}
                            try:
                                batch_res = await self.stratz.get_matches_batch(batch_mids)
                                stratz_map = batch_res.matches
                            except (
                                QuotaExhaustedError,
                                StratzBatchFallbackError,
                                StratzGraphQLError,
                                StratzTransientError,
                                httpx.HTTPError,
                            ) as exc:
                                if isinstance(exc, StratzGraphQLError) and (
                                    "HTTP 401" in str(exc) or "HTTP 403" in str(exc)
                                ):
                                    raise
                                logger.info(
                                    "Repair STRATZ batch skipped (%s); falling back to OpenDota",
                                    exc,
                                )
                                stratz_failed = True
                                need_opendota_mids.extend(stratz_target_mids[start_i:])
                                break

                            for mid in batch_mids:
                                row = target_rows[mid]
                                checked_mids.add(mid)
                                stratz_checked_mids.add(mid)
                                m_slots, bex_slots = defects_by_mid[mid]
                                fixed = apply_stratz_repair_to_row(
                                    row,
                                    stratz_map.get(mid),
                                    ctx.vocab,
                                    item_aliases=aliases,
                                    missing_by_slot=m_slots,
                                    broken_bex_slots=bex_slots,
                                )
                                still_m, still_bex = find_row_defects(
                                    row,
                                    valid_item_ids=valid_ids,
                                    item_aliases=aliases,
                                    non_purchasable_ids=non_purch,
                                )
                                if fixed and not still_m and not still_bex:
                                    repaired_mids.add(mid)
                                    shard_stratz_fixed += 1
                                    processed_records.append((mid, "repaired"))
                                else:
                                    if fixed:
                                        repaired_mids.add(mid)
                                        shard_stratz_fixed += 1
                                        stratz_partial_mids.add(mid)
                                        defects_by_mid[mid] = (still_m, still_bex)
                                    need_opendota_mids.append(mid)

                    for mid in need_opendota_mids:
                        if od_budget <= 0 or not self.opendota.rate_limiter.has_spare_capacity(
                            min_day_remaining=min_opendota_day_reserve, min_minute_remaining=5
                        ):
                            stopped_early_on_quota = True
                            break
                        m_slots, bex_slots = defects_by_mid[mid]
                        try:
                            od_match = await self.opendota.get_match(mid)
                            od_budget -= 1
                        except QuotaExhaustedError:
                            stopped_early_on_quota = True
                            break
                        except (OpenDotaTransientError, httpx.HTTPError) as exc:
                            if isinstance(
                                exc, httpx.HTTPStatusError
                            ) and exc.response.status_code in (401, 403):
                                raise
                            logger.warning("Repair OpenDota error on match %d: %s", mid, exc)
                            stopped_early_on_quota = True
                            break

                        checked_mids.add(mid)
                        od_handled_mids.add(mid)
                        fixed_od = apply_opendota_repair_to_row(
                            target_rows[mid],
                            od_match,
                            ctx.vocab,
                            short_to_canon=short_to_canon,
                            missing_by_slot=m_slots,
                            broken_bex_slots=bex_slots,
                        )
                        if fixed_od:
                            repaired_mids.add(mid)
                            shard_od_fixed += 1
                            processed_records.append((mid, "repaired"))
                        elif mid in stratz_partial_mids:
                            processed_records.append((mid, "repaired"))
                        else:
                            shard_unrecoverable += 1
                            processed_records.append((mid, "unrecoverable"))

                    for mid in need_opendota_mids:
                        if mid in stratz_checked_mids and mid not in od_handled_mids:
                            processed_records.append((mid, "stratz_checked"))

                    res.matches_checked += len(checked_mids)
                    res.repaired_via_stratz += shard_stratz_fixed
                    res.repaired_via_opendota += shard_od_fixed
                    res.unrecoverable += shard_unrecoverable

                    if repaired_mids:
                        # Pass 2b: stream batches out replacing only repaired rows.
                        rebuilt_path, shard_meta = _rewrite_shard_streaming(
                            local_parquet,
                            tmp_path / "out",
                            {mid: target_rows[mid] for mid in repaired_mids},
                            chunk_size=DEFAULT_PARQUET_CHUNK_SIZE,
                        )
                        commit_msg = (
                            f"Repair {len(repaired_mids)} matches in {Path(path_in_repo).name} "
                            f"via STRATZ/OpenDota for patch {ctx.gv_name}"
                        )
                        await self.hf_storage.replace_shard_and_update_manifest(
                            gv_id=ctx.gv_id,
                            gv_name=ctx.gv_name,
                            as_of_datetime=ctx.as_of_datetime,
                            path_in_repo=path_in_repo,
                            shard_path=rebuilt_path,
                            shard_meta=shard_meta,
                            commit_message=commit_msg,
                        )
                        res.shards_uploaded += 1

                    if processed_records:
                        self.db.mark_repaired_matches(processed_records)
                        for mid, status in processed_records:
                            if status == "stratz_checked":
                                waiting_stratz_checked_mids.add(mid)
                            else:
                                waiting_stratz_checked_mids.discard(mid)

                    if (
                        not stopped_early_on_quota
                        and remaining_after_slice == 0
                        and not waiting_stratz_checked_mids
                    ):
                        self.db.mark_shard_repaired(path_in_repo)
                        repaired_shards.add(path_in_repo)
                    elif (
                        not stratz_failed
                        and remaining_after_slice == 0
                        and (has_stratz or waiting_stratz_checked_mids)
                    ):
                        self.db.mark_shard_stratz_checked(path_in_repo)
                        stratz_checked_shards.add(path_in_repo)

                    logger.info(
                        "Repair slice on %s: checked=%d processed=%d stratz_fixed=%d od_fixed=%d unrecoverable=%d uploaded=%s stopped_on_quota=%s",
                        path_in_repo,
                        len(checked_mids),
                        len(processed_records),
                        shard_stratz_fixed,
                        shard_od_fixed,
                        shard_unrecoverable,
                        bool(repaired_mids),
                        stopped_early_on_quota,
                    )
                    del target_rows
            finally:
                pa.default_memory_pool().release_unused()
                gc.collect()

        return res


async def _run_cli(args: argparse.Namespace) -> int:
    settings = CollectorSettings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    db = CollectorDB(settings.sqlite_path)
    has_od_key = settings.opendota_api_key is not None
    od_rl = build_opendota_rate_limiter(
        rpm=settings.opendota_rpm_limit,
        rpd=settings.opendota_rpd_limit,
        has_api_key=has_od_key,
    )

    async with httpx.AsyncClient(timeout=30.0) as http_client:
        stratz: StratzClient | None = None
        if settings.collector_backend == "hybrid":
            assert settings.stratz_token is not None
            stratz = StratzClient(
                token=settings.stratz_token.get_secret_value(),
                rate_limiter=build_stratz_rate_limiter(
                    rps=settings.stratz_rps_limit,
                    rpm=settings.stratz_rpm_limit,
                    rph=settings.stratz_rph_limit,
                    rpd=settings.stratz_rpd_limit,
                ),
                http_client=http_client,
            )
        opendota = OpenDotaClient(
            rate_limiter=od_rl,
            http_client=http_client,
            api_key=settings.opendota_api_key.get_secret_value() if has_od_key else None,
        )
        hf_storage = HFDatasetStorage(
            repo_id=settings.hf_repo_id,
            token=settings.hf_token.get_secret_value(),
        )
        patch_manager = PatchManager(
            target_game_version=settings.target_game_version,
            db=db,
            stratz=stratz,
            hf_storage=hf_storage,
            http_client=http_client,
            constants_cache_dir=settings.constants_cache_dir,
            parquet_dir=settings.parquet_dir,
            flush_batch_size=settings.batch_size,
        )
        try:
            ctx = await patch_manager.sync_patch(skip_hf_upload=True)
            repairer = ShardRepairer(
                db=db,
                hf_storage=hf_storage,
                opendota=opendota,
                stratz=stratz,
            )
            res = await repairer.repair_step(
                ctx,
                max_opendota_calls=args.max_opendota_calls,
                max_shards=args.max_shards,
                min_opendota_day_reserve=args.min_opendota_reserve,
            )
            logger.info("Repair finished: %s", res)
        finally:
            db.close()
    return 0


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Repair historical HF Parquet shards missing items via STRATZ + OpenDota.",
    )
    parser.add_argument("--max-opendota-calls", type=int, default=500)
    parser.add_argument("--max-shards", type=int, default=2)
    parser.add_argument("--min-opendota-reserve", type=int, default=150)
    return asyncio.run(_run_cli(parser.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(cli())
