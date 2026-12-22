"""Resumable repair of historical HF Parquet shards missing items or Bex stats via STRATZ + OpenDota."""

from __future__ import annotations

import argparse
import asyncio
import gc
import logging
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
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
from collector.parquet_writer import DEFAULT_PARQUET_CHUNK_SIZE, write_parquet_shard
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
)
from shared.vocab import extract_key_item_purchases

logger = logging.getLogger("d2oracle.repair")

STRATZ_REPAIR_BATCH_SIZE: int = 20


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

            res.shards_scanned += 1
            with tempfile.TemporaryDirectory(prefix="d2oracle_repair_") as tmpdir:
                tmp_path = Path(tmpdir)
                local_parquet = await self.hf_storage.download_file(path_in_repo, tmp_path / "dl")
                rows = pq.read_table(local_parquet).to_pylist()
                if not rows:
                    self.db.mark_shard_repaired(path_in_repo)
                    continue

                defects_by_idx: dict[int, tuple[dict[int, set[int]], list[int]]] = {}
                defect_match_ids: list[int] = []
                for idx, row in enumerate(rows):
                    m_slots, bex_slots = find_row_defects(
                        row,
                        valid_item_ids=valid_ids,
                        item_aliases=aliases,
                        non_purchasable_ids=non_purch,
                    )
                    if m_slots or bex_slots:
                        defects_by_idx[idx] = (m_slots, bex_slots)
                        defect_match_ids.append(int(row["match_id"]))

                already_done = self.db.get_repaired_match_ids(defect_match_ids)
                pending_indices = [
                    idx for idx in defects_by_idx if int(rows[idx]["match_id"]) not in already_done
                ]

                if not pending_indices:
                    self.db.mark_shard_repaired(path_in_repo)
                    logger.info(
                        "Shard %s has no remaining unattempted defects; marked clean", path_in_repo
                    )
                    continue

                shards_attempted += 1
                slice_cap = od_budget if has_od else STRATZ_REPAIR_BATCH_SIZE * 3
                target_indices = pending_indices[:slice_cap]
                remaining_after_slice = len(pending_indices) - len(target_indices)
                repaired_row_indices: set[int] = set()
                checked_row_indices: set[int] = set()
                shard_stratz_fixed = 0
                shard_od_fixed = 0
                shard_unrecoverable = 0
                processed_records: list[tuple[int, str]] = []
                stratz_partial_indices: set[int] = set()
                need_opendota_indices: list[int] = []

                if has_stratz:
                    assert self.stratz is not None
                    for start_i in range(0, len(target_indices), STRATZ_REPAIR_BATCH_SIZE):
                        batch_idxs = target_indices[start_i : start_i + STRATZ_REPAIR_BATCH_SIZE]
                        batch_mids = [int(rows[i]["match_id"]) for i in batch_idxs]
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
                                "Repair STRATZ batch skipped (%s); falling back to OpenDota", exc
                            )
                            need_opendota_indices.extend(target_indices[start_i:])
                            break

                        for row_idx in batch_idxs:
                            checked_row_indices.add(row_idx)
                            mid = int(rows[row_idx]["match_id"])
                            m_slots, bex_slots = defects_by_idx[row_idx]
                            fixed = apply_stratz_repair_to_row(
                                rows[row_idx],
                                stratz_map.get(mid),
                                ctx.vocab,
                                item_aliases=aliases,
                                missing_by_slot=m_slots,
                                broken_bex_slots=bex_slots,
                            )
                            still_m, still_bex = find_row_defects(
                                rows[row_idx],
                                valid_item_ids=valid_ids,
                                item_aliases=aliases,
                                non_purchasable_ids=non_purch,
                            )
                            if fixed and not still_m and not still_bex:
                                repaired_row_indices.add(row_idx)
                                shard_stratz_fixed += 1
                                processed_records.append((mid, "repaired"))
                            else:
                                if fixed:
                                    repaired_row_indices.add(row_idx)
                                    shard_stratz_fixed += 1
                                    stratz_partial_indices.add(row_idx)
                                    defects_by_idx[row_idx] = (still_m, still_bex)
                                need_opendota_indices.append(row_idx)
                else:
                    need_opendota_indices = list(target_indices)

                for row_idx in need_opendota_indices:
                    if od_budget <= 0 or not self.opendota.rate_limiter.has_spare_capacity(
                        min_day_remaining=min_opendota_day_reserve, min_minute_remaining=5
                    ):
                        stopped_early_on_quota = True
                        break
                    mid = int(rows[row_idx]["match_id"])
                    m_slots, bex_slots = defects_by_idx[row_idx]
                    try:
                        od_match = await self.opendota.get_match(mid)
                        od_budget -= 1
                    except QuotaExhaustedError:
                        stopped_early_on_quota = True
                        break
                    except (OpenDotaTransientError, httpx.HTTPError) as exc:
                        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (
                            401,
                            403,
                        ):
                            raise
                        logger.warning("Repair OpenDota error on match %d: %s", mid, exc)
                        stopped_early_on_quota = True
                        break

                    checked_row_indices.add(row_idx)
                    fixed_od = apply_opendota_repair_to_row(
                        rows[row_idx],
                        od_match,
                        ctx.vocab,
                        short_to_canon=short_to_canon,
                        missing_by_slot=m_slots,
                        broken_bex_slots=bex_slots,
                    )
                    if fixed_od:
                        repaired_row_indices.add(row_idx)
                        shard_od_fixed += 1
                        processed_records.append((mid, "repaired"))
                    elif row_idx in stratz_partial_indices:
                        processed_records.append((mid, "repaired"))
                    else:
                        shard_unrecoverable += 1
                        processed_records.append((mid, "unrecoverable"))

                res.matches_checked += len(checked_row_indices)
                res.repaired_via_stratz += shard_stratz_fixed
                res.repaired_via_opendota += shard_od_fixed
                res.unrecoverable += shard_unrecoverable

                if repaired_row_indices:
                    rebuilt_path, shard_meta = write_parquet_shard(
                        rows, tmp_path / "out", chunk_size=DEFAULT_PARQUET_CHUNK_SIZE
                    )
                    commit_msg = (
                        f"Repair {len(repaired_row_indices)} matches in {Path(path_in_repo).name} "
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

                if not stopped_early_on_quota and remaining_after_slice == 0:
                    self.db.mark_shard_repaired(path_in_repo)

                logger.info(
                    "Repair slice on %s: checked=%d processed=%d stratz_fixed=%d od_fixed=%d unrecoverable=%d uploaded=%s stopped_on_quota=%s",
                    path_in_repo,
                    len(checked_row_indices),
                    len(processed_records),
                    shard_stratz_fixed,
                    shard_od_fixed,
                    shard_unrecoverable,
                    bool(repaired_row_indices),
                    stopped_early_on_quota,
                )
                del rows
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
