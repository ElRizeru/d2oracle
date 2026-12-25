"""Patch detection, auto-switching, buffer flushing, and vocab synchronization."""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from collector.clients.hf_storage import HFDatasetStorage, patch_data_prefix
from collector.clients.stratz import StratzClient
from collector.db import CollectorDB
from collector.parquet_writer import write_parquet_shard
from shared.constants import PARQUET_SCHEMA_VERSION, VOCAB_SCHEMA_VERSION
from shared.dotaconstants import atomic_write_text, fetch_dotaconstants
from shared.valve_datafeed import (
    DATAFEED_FETCH_ERRORS,
    fetch_valve_constants,
    fetch_valve_hero_list,
    fetch_valve_item_list,
    fetch_valve_patchnotes_list,
)
from shared.vocab import build_vocab

logger = logging.getLogger(__name__)
_VALVE_AHEAD_RECENT_LOOKBACK_SEC = 7200
_VALVE_AHEAD_DEPLOY_OFFSET_SEC = 43200


@dataclass
class ActivePatchContext:
    """Currently active Dota 2 patch metadata and built vocabulary."""

    gv_id: int
    gv_name: str
    as_of_datetime: int
    vocab: dict[str, Any]
    switched: bool = False
    stratz_gv_ids: tuple[int, ...] = ()
    min_start_datetime: int = 0
    max_start_datetime: int | None = None
    valve_ahead: bool = False


class PatchManager:
    """Manages active gameVersionId resolution, patch transitions, and HF shard flushes."""

    def __init__(
        self,
        *,
        target_game_version: str,
        db: CollectorDB,
        stratz: StratzClient | None = None,
        hf_storage: HFDatasetStorage,
        http_client: httpx.AsyncClient,
        constants_cache_dir: Path,
        parquet_dir: Path,
        wall_clock: Callable[[], float] = time.time,
        use_valve_datafeed: bool = True,
        flush_batch_size: int = 5000,
    ) -> None:
        self.target_game_version = target_game_version
        self.db = db
        self.stratz = stratz
        self.hf_storage = hf_storage
        self.http_client = http_client
        self.constants_cache_dir = constants_cache_dir
        self.parquet_dir = parquet_dir
        self._wall_clock = wall_clock
        self.use_valve_datafeed = use_valve_datafeed
        self.flush_batch_size = max(1, int(flush_batch_size))
        self.constants_cache_dir.mkdir(parents=True, exist_ok=True)
        self.parquet_dir.mkdir(parents=True, exist_ok=True)
        self._last_checked_at: float = 0.0
        self.current: ActivePatchContext | None = None

    def _select_target_version(self, versions: list[dict[str, Any]]) -> dict[str, Any]:
        valid = [
            v for v in versions if v.get("id") is not None and v.get("asOfDateTime") is not None
        ]
        if not valid:
            raise RuntimeError("STRATZ returned no valid gameVersions")

        if self.target_game_version == "auto":
            return max(valid, key=lambda v: (int(v["asOfDateTime"]), int(v["id"])))

        target_id = int(self.target_game_version)
        for v in valid:
            if int(v["id"]) == target_id:
                return v
        raise RuntimeError(f"TARGET_GAME_VERSION={target_id} not found in STRATZ gameVersions")

    def _resolve_target_patch(
        self,
        stratz_versions: list[dict[str, Any]],
        valve_patches: list[dict[str, Any]],
        prev_active: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], int, tuple[int, ...], int, int | None, bool]:
        """Resolve active patch combining STRATZ gameVersions and Valve patchnoteslist.

        Returns (target_dict, stratz_constants_gv_id, stratz_gv_ids,
                 min_start_datetime, max_start_datetime, valve_ahead).
        """
        stratz_target = self._select_target_version(stratz_versions)
        stratz_id = int(stratz_target["id"])
        stratz_name = str(stratz_target["name"])
        stratz_as_of = int(stratz_target["asOfDateTime"])

        clean_valve = sorted(
            (
                p
                for p in valve_patches
                if isinstance(p, dict)
                and p.get("patch_number")
                and p.get("patch_timestamp") is not None
            ),
            key=lambda p: int(p["patch_timestamp"]),
        )

        if self.target_game_version != "auto":
            max_start: int | None = None
            target_norm = stratz_name.strip().lower()
            matched_idx = next(
                (
                    i
                    for i, p in enumerate(clean_valve)
                    if str(p["patch_number"]).strip().lower() == target_norm
                ),
                None,
            )
            if matched_idx is not None and matched_idx + 1 < len(clean_valve):
                max_start = int(clean_valve[matched_idx + 1]["patch_timestamp"])
            elif matched_idx is None and clean_valve:
                later = [p for p in clean_valve if int(p["patch_timestamp"]) > stratz_as_of + 86400]
                if later:
                    max_start = int(later[0]["patch_timestamp"])
            return stratz_target, stratz_id, (stratz_id,), 0, max_start, False

        if not clean_valve:
            return stratz_target, stratz_id, (stratz_id,), 0, None, False

        valve_latest = clean_valve[-1]
        valve_latest_name = str(valve_latest["patch_number"]).strip()
        valve_latest_ts = int(valve_latest["patch_timestamp"])
        stratz_names_lower = {str(v.get("name") or "").strip().lower() for v in stratz_versions}

        if valve_latest_name.lower() not in stratz_names_lower and valve_latest_ts > stratz_as_of:
            stratz_norm = stratz_name.strip().lower()
            matched_idx = next(
                (
                    i
                    for i, p in enumerate(clean_valve)
                    if str(p["patch_number"]).strip().lower() == stratz_norm
                ),
                None,
            )
            if matched_idx is not None:
                offset = max(1, len(clean_valve) - 1 - matched_idx)
            else:
                offset = max(
                    1,
                    sum(1 for p in clean_valve if int(p["patch_timestamp"]) > stratz_as_of + 86400),
                )

            synthetic_id = stratz_id + offset
            now_ts = int(self._wall_clock())
            prev_same_name = (
                prev_active is not None
                and str(prev_active.get("name") or "").strip().lower() == valve_latest_name.lower()
            )
            deploy_floor = valve_latest_ts + _VALVE_AHEAD_DEPLOY_OFFSET_SEC
            if prev_same_name and prev_active is not None and prev_active.get("minStartDateTime"):
                min_start = int(prev_active["minStartDateTime"])
            elif now_ts >= deploy_floor:
                min_start = deploy_floor
            else:
                min_start = max(valve_latest_ts, now_ts - _VALVE_AHEAD_RECENT_LOOKBACK_SEC)

            target = {
                "id": synthetic_id,
                "name": valve_latest_name,
                "asOfDateTime": valve_latest_ts,
            }
            return target, stratz_id, (stratz_id, synthetic_id), min_start, None, True

        return stratz_target, stratz_id, (stratz_id,), 0, None, False

    def _resolve_valve_only_patch(
        self,
        valve_patches: list[dict[str, Any]],
        prev_active: dict[str, Any] | None,
        hf_latest: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], int, tuple[int, ...], int, int | None, bool]:
        """Resolve active patch strictly from Valve patchnoteslist without STRATZ."""
        clean_valve = sorted(
            (
                p
                for p in valve_patches
                if isinstance(p, dict)
                and p.get("patch_number")
                and p.get("patch_timestamp") is not None
            ),
            key=lambda p: int(p["patch_timestamp"]),
        )
        if not clean_valve:
            raise RuntimeError("Valve datafeed returned no valid patches")

        latest = clean_valve[-1]
        latest_name = str(latest["patch_number"]).strip()
        latest_ts = int(latest["patch_timestamp"])

        anchor_id: int | None = None
        anchor_name: str | None = None
        if prev_active is not None and prev_active.get("id") is not None:
            anchor_id = int(prev_active["id"])
            anchor_name = str(prev_active.get("name") or "").strip()
        elif isinstance(hf_latest, dict) and hf_latest.get("game_version_id") is not None:
            anchor_id = int(hf_latest["game_version_id"])
            anchor_name = str(hf_latest.get("game_version_name") or "").strip()

        if self.target_game_version != "auto":
            target_id = int(self.target_game_version)
            target_name = (
                anchor_name
                if anchor_id is not None and anchor_id == target_id and anchor_name
                else latest_name
            )
            matched_idx = next(
                (
                    i
                    for i, p in enumerate(clean_valve)
                    if str(p["patch_number"]).strip().lower() == target_name.lower()
                ),
                None,
            )
            target_ts = (
                int(clean_valve[matched_idx]["patch_timestamp"])
                if matched_idx is not None
                else latest_ts
            )
            max_start = (
                int(clean_valve[matched_idx + 1]["patch_timestamp"])
                if matched_idx is not None and matched_idx + 1 < len(clean_valve)
                else None
            )
            target = {"id": target_id, "name": target_name, "asOfDateTime": target_ts}
            return target, target_id, (target_id,), 0, max_start, False

        if anchor_id is not None and anchor_name:
            if anchor_name.lower() == latest_name.lower():
                gv_id = anchor_id
            else:
                matched_idx = next(
                    (
                        i
                        for i, p in enumerate(clean_valve)
                        if str(p["patch_number"]).strip().lower() == anchor_name.lower()
                    ),
                    None,
                )
                offset = (
                    max(1, len(clean_valve) - 1 - matched_idx) if matched_idx is not None else 1
                )
                gv_id = anchor_id + offset
        else:
            gv_id = len(clean_valve)

        target = {
            "id": gv_id,
            "name": latest_name,
            "asOfDateTime": latest_ts,
        }
        return target, gv_id, (gv_id,), 0, None, False

    def _vocab_cache_path(self, gv_id: int) -> Path:
        return self.constants_cache_dir / f"vocab_{int(gv_id)}.json"

    @staticmethod
    def _load_valid_local_vocab(
        vocab_path: Path, gv_id: int, expected_name: str | None = None
    ) -> dict[str, Any] | None:
        if not vocab_path.exists():
            return None
        try:
            data = json.loads(vocab_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        if data.get("schema_version") != VOCAB_SCHEMA_VERSION:
            return None
        if int(data.get("game_version_id") or -1) != int(gv_id):
            return None
        if expected_name is not None and str(data.get("game_version_name") or "") != expected_name:
            return None
        return data

    @staticmethod
    def _hf_manifest_needs_update(
        hf_latest: dict[str, Any] | None,
        *,
        gv_id: int,
        expected_vocab_path: str,
    ) -> bool:
        if not isinstance(hf_latest, dict):
            return True
        if int(hf_latest.get("game_version_id") or -1) != int(gv_id):
            return True
        if hf_latest.get("schema_version") != PARQUET_SCHEMA_VERSION:
            return True
        if hf_latest.get("parquet_schema_version") != PARQUET_SCHEMA_VERSION:
            return True
        if hf_latest.get("vocab_schema_version") != VOCAB_SCHEMA_VERSION:
            return True
        return hf_latest.get("vocab_path") != expected_vocab_path

    async def flush_buffer_for_patch(
        self,
        *,
        gv_id: int,
        gv_name: str,
        as_of_datetime: int,
        is_active_patch: bool,
        limit: int | None = None,
        chunk_size: int = 500,
    ) -> dict[str, Any] | None:
        """Stream buffered matches for gv_id into a zstd Parquet shard, upload to HF, and clean up."""
        if self.db.count_buffered_matches(gv_id) == 0:
            return None

        match_ids: list[int] = []

        def _record_stream():
            for chunk in self.db.iter_buffered_matches_chunks(
                gv_id, limit=limit, chunk_size=chunk_size
            ):
                for mid, rec in chunk:
                    match_ids.append(mid)
                    yield rec

        shard_path, shard_meta = write_parquet_shard(
            _record_stream(),
            self.parquet_dir,
            chunk_size=chunk_size,
        )
        gc.collect()
        try:
            manifest = await self.hf_storage.upload_shard_and_update_manifest(
                gv_id=gv_id,
                gv_name=gv_name,
                as_of_datetime=as_of_datetime,
                shard_path=shard_path,
                shard_meta=shard_meta,
                is_active_patch=is_active_patch,
            )
            self.db.delete_buffered_matches(match_ids)
            return manifest
        finally:
            if shard_path.exists():
                shard_path.unlink()

    async def _flush_all_buffered_for_patch(
        self,
        *,
        gv_id: int,
        gv_name: str,
        as_of_datetime: int,
        is_active_patch: bool,
    ) -> None:
        """Flush all buffered rows for gv_id in bounded batch_size shards to avoid VPS OOM."""
        while True:
            before = self.db.count_buffered_matches(gv_id)
            if before <= 0:
                break
            await self.flush_buffer_for_patch(
                gv_id=gv_id,
                gv_name=gv_name,
                as_of_datetime=as_of_datetime,
                is_active_patch=is_active_patch,
                limit=self.flush_batch_size,
            )
            if self.db.count_buffered_matches(gv_id) >= before:
                break

    async def _build_and_save_vocab(
        self,
        target: dict[str, Any],
        *,
        stratz_constants_gv_id: int | None = None,
    ) -> dict[str, Any]:
        gv_id = int(target["id"])
        gv_name = str(target["name"])
        query_gv_id = int(stratz_constants_gv_id if stratz_constants_gv_id is not None else gv_id)

        stratz_consts: dict[str, Any] = {}
        if self.stratz is not None:
            stratz_consts = await self.stratz.get_constants(query_gv_id)

        valve_consts: dict[str, Any] | None = None
        if self.use_valve_datafeed:
            try:
                valve_consts = await fetch_valve_constants(
                    self.http_client,
                    patch_name=gv_name,
                    cache_dir=self.constants_cache_dir,
                )
            except DATAFEED_FETCH_ERRORS as exc:
                if self.stratz is None:
                    raise
                logger.warning(
                    "Failed to fetch Valve datafeed constants (%s); continuing with STRATZ + dotaconstants",
                    exc,
                )

        try:
            odota_consts = await fetch_dotaconstants(
                self.http_client, cache_dir=self.constants_cache_dir
            )
        except (httpx.HTTPError, ValueError, OSError) as exc:
            if valve_consts is None:
                raise
            logger.warning(
                "Failed to fetch odota/dotaconstants (%s); continuing with Valve datafeed",
                exc,
            )
            odota_consts = {}

        vocab = build_vocab(
            target,
            stratz_consts,
            odota_consts,
            valve_datafeed=valve_consts,
        )
        atomic_write_text(
            self._vocab_cache_path(gv_id),
            json.dumps(vocab, ensure_ascii=False, indent=2),
        )
        return vocab

    async def sync_patch(
        self, *, force: bool = False, skip_hf_upload: bool = False
    ) -> ActivePatchContext:
        """Check Valve patchnoteslist (+ optional STRATZ gameVersions) and handle setup or live switch."""
        self._last_checked_at = time.monotonic()
        versions: list[dict[str, Any]] = []
        if self.stratz is not None:
            versions = await self.stratz.get_game_versions()

        valve_patches: list[dict[str, Any]] = []
        if self.use_valve_datafeed or self.stratz is None:
            try:
                valve_patches = await fetch_valve_patchnotes_list(
                    self.http_client, cache_dir=self.constants_cache_dir
                )
            except DATAFEED_FETCH_ERRORS as exc:
                if self.stratz is None:
                    raise
                logger.warning(
                    "Failed to fetch Valve patchnoteslist (%s); using STRATZ gameVersions",
                    exc,
                )

        prev = self.db.get_active_patch()
        hf_latest: dict[str, Any] | None = None
        if self.stratz is None:
            if prev is None:
                hf_latest = await self.hf_storage.read_latest_manifest()
            (
                target,
                stratz_consts_gv_id,
                stratz_gv_ids,
                min_start_datetime,
                max_start_datetime,
                valve_ahead,
            ) = self._resolve_valve_only_patch(valve_patches, prev, hf_latest)
        else:
            (
                target,
                stratz_consts_gv_id,
                stratz_gv_ids,
                min_start_datetime,
                max_start_datetime,
                valve_ahead,
            ) = self._resolve_target_patch(versions, valve_patches, prev)

        new_id = int(target["id"])
        new_name = str(target["name"])
        new_as_of = int(target["asOfDateTime"])

        prev_same_name = (
            prev is not None
            and str(prev.get("name") or "").strip().lower() == new_name.strip().lower()
        )
        same_name_id_mismatch = prev is not None and int(prev["id"]) != new_id and prev_same_name
        valve_ahead_resolved = prev is not None and bool(prev.get("valveAhead")) and not valve_ahead
        switched = prev is not None and int(prev["id"]) != new_id and not prev_same_name

        if switched and prev is not None:
            old_id = int(prev["id"])
            old_name = str(prev["name"])
            old_as_of = int(prev["asOfDateTime"])
            logger.warning(
                "Detected Dota 2 patch switch: %s (gv=%d) -> %s (gv=%d)",
                old_name,
                old_id,
                new_name,
                new_id,
            )
            if not skip_hf_upload:
                await self._flush_all_buffered_for_patch(
                    gv_id=old_id,
                    gv_name=old_name,
                    as_of_datetime=old_as_of,
                    is_active_patch=False,
                )
                for stray_gv in self.db.buffered_game_versions():
                    if stray_gv != new_id:
                        stray_meta = next(
                            (v for v in versions if int(v["id"]) == stray_gv),
                            {"id": stray_gv, "name": f"gv{stray_gv}", "asOfDateTime": 0},
                        )
                        await self._flush_all_buffered_for_patch(
                            gv_id=stray_gv,
                            gv_name=str(stray_meta["name"]),
                            as_of_datetime=int(stray_meta.get("asOfDateTime") or 0),
                            is_active_patch=False,
                        )

        vocab_path = self._vocab_cache_path(new_id)
        local_vocab = self._load_valid_local_vocab(vocab_path, new_id, expected_name=new_name)

        # Detect mid-patch hero or item releases without bumping patch name.
        catalog_drift = False
        if local_vocab is not None and self.use_valve_datafeed:
            try:
                valve_heroes = await fetch_valve_hero_list(
                    self.http_client, cache_dir=self.constants_cache_dir
                )
                valve_hero_ids = {int(h["id"]) for h in valve_heroes if h.get("id") is not None}
                local_hero_ids = {
                    int(k) for k in ((local_vocab.get("heroes") or {}).get("by_id") or {})
                }
                missing_heroes = sorted(valve_hero_ids - local_hero_ids)
                if missing_heroes:
                    logger.warning(
                        "Detected mid-patch hero release in Valve datafeed (new hero IDs=%s); rebuilding vocab.json",
                        missing_heroes,
                    )
                    catalog_drift = True
            except DATAFEED_FETCH_ERRORS as exc:
                logger.warning("Valve herolist drift check failed (%s); keeping cached vocab", exc)

            if not catalog_drift:
                try:
                    valve_items = await fetch_valve_item_list(
                        self.http_client, cache_dir=self.constants_cache_dir
                    )
                    valve_item_ids = {
                        int(it["id"])
                        for it in valve_items
                        if it.get("id") is not None
                        and not str(it.get("name") or "").startswith("item_recipe_")
                        and int(
                            it["neutral_item_tier"]
                            if it.get("neutral_item_tier") is not None
                            else -1
                        )
                        == -1
                    }
                    items_sec = local_vocab.get("items") or {}
                    known_item_ids = {int(k) for k in (items_sec.get("by_id") or {})} | {
                        int(k) for k in (items_sec.get("aliases") or {})
                    }
                    itemdata_cache = (
                        self.constants_cache_dir / "valve_datafeed" / "itemdata_by_id.json"
                    )
                    if itemdata_cache.exists():
                        with contextlib.suppress(OSError, ValueError):
                            cached_itemdata = json.loads(itemdata_cache.read_text(encoding="utf-8"))
                            if isinstance(cached_itemdata, dict):
                                for k in cached_itemdata:
                                    with contextlib.suppress(TypeError, ValueError):
                                        known_item_ids.add(int(k))
                    missing_items = sorted(valve_item_ids - known_item_ids)
                    if missing_items:
                        logger.warning(
                            "Detected mid-patch item release in Valve datafeed (new item IDs=%s); rebuilding vocab.json",
                            missing_items,
                        )
                        catalog_drift = True
                except DATAFEED_FETCH_ERRORS as exc:
                    logger.warning(
                        "Valve itemlist drift check failed (%s); keeping cached vocab", exc
                    )

        hf_needs_update = False
        if not skip_hf_upload and (
            force
            or prev is None
            or switched
            or same_name_id_mismatch
            or valve_ahead_resolved
            or catalog_drift
            or local_vocab is None
            or self.current is None
        ):
            if hf_latest is None:
                hf_latest = await self.hf_storage.read_latest_manifest()
            expected_vocab_path = f"{patch_data_prefix(new_id, new_name)}/vocab.json"
            hf_needs_update = self._hf_manifest_needs_update(
                hf_latest, gv_id=new_id, expected_vocab_path=expected_vocab_path
            )

        must_rebuild_vocab = (
            force
            or prev is None
            or switched
            or same_name_id_mismatch
            or valve_ahead_resolved
            or catalog_drift
            or local_vocab is None
        )
        needs_vocab_sync = must_rebuild_vocab or hf_needs_update

        if needs_vocab_sync:
            if local_vocab is not None and not must_rebuild_vocab:
                vocab = local_vocab
            else:
                vocab = await self._build_and_save_vocab(
                    target, stratz_constants_gv_id=stratz_consts_gv_id
                )
            if not skip_hf_upload:
                await self.hf_storage.ensure_repo()
                remote_vocab_path = await self.hf_storage.upload_vocab(new_id, new_name, vocab)
                if switched or same_name_id_mismatch or hf_needs_update:
                    await self.hf_storage.update_manifest_for_patch(
                        new_id, new_name, new_as_of, remote_vocab_path
                    )
        else:
            assert local_vocab is not None
            vocab = local_vocab

        if same_name_id_mismatch and prev is not None:
            old_id = int(prev["id"])
            migrated = self.db.migrate_buffered_game_version(old_id, new_id)
            logger.warning(
                "Reconciled Valve-ahead gameVersionId for patch %s: %d -> %d (migrated %d buffered matches)",
                new_name,
                old_id,
                new_id,
                migrated,
            )

        if switched:
            self.db.switch_active_patch(
                new_id,
                new_name,
                new_as_of,
                min_start_datetime=min_start_datetime if valve_ahead else None,
                valve_ahead=valve_ahead,
            )
        else:
            self.db.set_active_patch(
                new_id,
                new_name,
                new_as_of,
                min_start_datetime=min_start_datetime if valve_ahead else None,
                valve_ahead=valve_ahead,
            )
        self.current = ActivePatchContext(
            gv_id=new_id,
            gv_name=new_name,
            as_of_datetime=new_as_of,
            vocab=vocab,
            switched=switched,
            stratz_gv_ids=stratz_gv_ids,
            min_start_datetime=min_start_datetime,
            max_start_datetime=max_start_datetime,
            valve_ahead=valve_ahead,
        )
        return self.current

    def should_check_patch(self, interval_seconds: int) -> bool:
        if self.current is None:
            return True
        return (time.monotonic() - self._last_checked_at) >= interval_seconds
