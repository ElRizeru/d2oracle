"""CLI entrypoint and main orchestration loop for the d2oracle match collector."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import signal
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
from huggingface_hub.errors import (
    EntryNotFoundError,
    HfHubHTTPError,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
)

from collector.clients.hf_storage import HFDatasetStorage, HFStorageError, is_hf_auth_error
from collector.clients.opendota import OpenDotaClient, OpenDotaTransientError
from collector.clients.steam import SteamAPIError, SteamClient, SteamTransientError
from collector.clients.stratz import (
    StratzBatchFallbackError,
    StratzClient,
    StratzGraphQLError,
    StratzTransientError,
)
from collector.config import CollectorSettings
from collector.db import CollectorDB
from collector.discovery import DiscoveryEngine
from collector.patch_manager import ActivePatchContext, PatchManager
from collector.rate_limit import (
    QuotaExhaustedError,
    build_opendota_rate_limiter,
    build_steam_rate_limiter,
    build_stratz_rate_limiter,
)
from collector.repair import ShardRepairer
from collector.validator import (
    _parse_league_id,
    find_missing_key_items_from_finals,
    prevalidate_opendota_match,
    prevalidate_stratz_match,
    validate_and_transform_match,
    validate_and_transform_opendota_match,
)
from shared.constants import (
    NON_PURCHASABLE_FINAL_SHORT_NAMES,
    PRO_GAME_MODE,
    PRO_MATCH_SOURCES,
    STEAM_GAME_MODE_TO_NAME,
)

logger = logging.getLogger("d2oracle.collector")
STRATZ_MATCH_BATCH_SIZE: int = 20
STRATZ_FETCH_CAP: int = 40
OPENDOTA_FETCH_CAP: int = 20
PUBLIC_DISCOVERY_PENDING_THRESHOLD: int = 15
STEAM_HISTORY_PENDING_THRESHOLD: int = 5
PUB_OPENDOTA_RECOVERY_PER_CYCLE_CAP: int = 12
REPAIR_BACKGROUND_INTERVAL_SECONDS: float = 1200.0
OPENDOTA_EXPLORER_PRO_INTERVAL_SECONDS: float = 7200.0
STEAM_HISTORY_MIN_EMPTY_BFS_STREAK: int = 3
STEAM_HISTORY_INTERVAL_SECONDS: float = 300.0
_HF_STORAGE_ERRORS: tuple[type[Exception], ...] = (
    HFStorageError,
    HfHubHTTPError,
    EntryNotFoundError,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
    httpx.HTTPError,
    OSError,
)


def _retry_max_attempts(source: str, reason: str | None) -> int:
    """Return retry attempt cap (higher for pro matches whose replays parse slower)."""
    if source in PRO_MATCH_SOURCES:
        return 4
    if source == "opendota_public" and reason == "unparsed":
        return 1
    return 2


def _is_auth_error(exc: BaseException) -> bool:
    """Return True for non-retryable HTTP 401/403 authentication errors across upstream APIs."""
    if is_hf_auth_error(exc):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403):
        return True
    if isinstance(exc, (StratzGraphQLError, SteamAPIError)):
        err_text = str(exc)
        return "HTTP 401" in err_text or "HTTP 403" in err_text
    return False


@dataclass
class RunSummary:
    """Summary returned at the end of a collector run."""

    gv_id: int
    gv_name: str
    collected: int
    rejected: int
    retried: int
    flushed_shards: int
    stats: dict[str, int]


class CollectorRunner:
    """Coordinates patch management, discovery, validation, buffering, and HF flushing."""

    def __init__(
        self,
        *,
        settings: CollectorSettings,
        db: CollectorDB,
        stratz: StratzClient | None = None,
        opendota: OpenDotaClient,
        hf_storage: HFDatasetStorage,
        patch_manager: PatchManager,
        discovery: DiscoveryEngine,
        steam: SteamClient | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.db = db
        self.stratz = stratz
        self.opendota = opendota
        self.hf_storage = hf_storage
        self.patch_manager = patch_manager
        self.discovery = discovery
        self.steam = steam
        self._clock = clock
        self._stop_requested = False
        self._stop_event = asyncio.Event()
        self._last_pro_discovery_at: float | None = None
        self._last_explorer_pro_discovery_at: float | None = None
        self._last_public_discovery_at: float | None = None
        self._last_steam_live_discovery_at: float | None = None
        self._last_opendota_live_discovery_at: float | None = None
        self._last_steam_history_at: float | None = None
        self._last_repair_at: float | None = None
        self._empty_bfs_streak: int = 0
        self._pub_od_recovery_this_cycle: int = 0
        self._repairer = ShardRepairer(
            db=db,
            hf_storage=hf_storage,
            opendota=opendota,
            stratz=stratz,
        )

    def request_stop(self) -> None:
        self._stop_requested = True
        self._stop_event.set()

    async def _sleep_interruptible(self, seconds: float) -> None:
        if self._stop_requested or seconds <= 0.0:
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop_event.wait(), timeout=float(seconds))

    async def _run_periodic_discovery(self, ctx: ActivePatchContext, *, pending_count: int) -> None:
        """Run periodic pro + Steam live discovery, and public OpenDota discovery when queue is low."""
        now = self._clock()
        effective_start = max(ctx.as_of_datetime, ctx.min_start_datetime)

        if (
            self._last_pro_discovery_at is None
            or (now - self._last_pro_discovery_at) >= self.settings.pro_discovery_interval_seconds
        ):
            try:
                await self.discovery.discover_pro_matches(effective_start)
            except QuotaExhaustedError as exc:
                logger.warning("Pro discovery skipped (OpenDota quota): %s", exc)
            except (OpenDotaTransientError, httpx.HTTPError) as exc:
                if _is_auth_error(exc):
                    raise
                logger.warning("Pro discovery skipped (transient error): %s", exc)
            else:
                self._last_pro_discovery_at = self._clock()

        if (
            self._last_explorer_pro_discovery_at is None
            or (now - self._last_explorer_pro_discovery_at)
            >= OPENDOTA_EXPLORER_PRO_INTERVAL_SECONDS
        ):
            try:
                await self.discovery.discover_opendota_explorer_pro_matches(effective_start)
            except QuotaExhaustedError as exc:
                logger.warning("Explorer pro discovery skipped (OpenDota quota): %s", exc)
            except (OpenDotaTransientError, httpx.HTTPError) as exc:
                if _is_auth_error(exc):
                    raise
                logger.warning("Explorer pro discovery skipped (transient error): %s", exc)
            else:
                self._last_explorer_pro_discovery_at = self._clock()

        if self.steam is not None and (
            self._last_steam_live_discovery_at is None
            or (now - self._last_steam_live_discovery_at)
            >= self.settings.steam_live_discovery_interval_seconds
        ):
            await self.discovery.discover_steam_live_seeds()
            self._last_steam_live_discovery_at = self._clock()

        if (
            self._last_opendota_live_discovery_at is None
            or (now - self._last_opendota_live_discovery_at)
            >= self.settings.steam_live_discovery_interval_seconds
        ):
            try:
                await self.discovery.discover_opendota_live_seeds()
            except QuotaExhaustedError as exc:
                logger.warning("OpenDota /live discovery skipped (quota): %s", exc)
            except (OpenDotaTransientError, httpx.HTTPError) as exc:
                if _is_auth_error(exc):
                    raise
                logger.warning("OpenDota /live discovery skipped (transient error): %s", exc)
            else:
                self._last_opendota_live_discovery_at = self._clock()

        should_run_public = (
            pending_count == 0 and not self.db.has_players()
            if (self.stratz is None and self.steam is not None)
            else pending_count < PUBLIC_DISCOVERY_PENDING_THRESHOLD
        )
        if should_run_public and (
            self._last_public_discovery_at is None
            or (now - self._last_public_discovery_at)
            >= self.settings.public_discovery_interval_seconds
        ):
            try:
                await self.discovery.discover_public_seeds(effective_start)
            except QuotaExhaustedError as exc:
                logger.warning("Public discovery skipped (OpenDota quota): %s", exc)
            except (OpenDotaTransientError, httpx.HTTPError) as exc:
                if _is_auth_error(exc):
                    raise
                logger.warning("Public discovery skipped (transient error): %s", exc)
            else:
                self._last_public_discovery_at = self._clock()

    async def _ensure_queue_has_matches(self, ctx: ActivePatchContext) -> int:
        cooldown = self.settings.match_retry_cooldown_seconds
        effective_start = max(ctx.as_of_datetime, ctx.min_start_datetime)
        stratz_gv_ids = ctx.stratz_gv_ids or (ctx.gv_id,)

        pending_count = self.db.count_pending_matches(retry_cooldown_seconds=cooldown)
        await self._run_periodic_discovery(ctx, pending_count=pending_count)

        pending_count = self.db.count_pending_matches(retry_cooldown_seconds=cooldown)
        if pending_count >= PUBLIC_DISCOVERY_PENDING_THRESHOLD:
            return pending_count

        if not self.db.has_players() and self.steam is not None:
            await self.discovery.discover_steam_live_seeds()
            self._last_steam_live_discovery_at = self._clock()

        if self.stratz is None:
            if self.db.has_players() and self.steam is not None:
                now_hist = self._clock()
                steam_hist_ready = (
                    self._last_steam_history_at is None
                    or (now_hist - self._last_steam_history_at) >= 60.0
                )
                if steam_hist_ready:
                    await self.discovery.discover_steam_player_history(effective_start)
                    self._last_steam_history_at = self._clock()
            return self.db.count_pending_matches(retry_cooldown_seconds=cooldown)

        # 1. Snowball BFS from already known Immortal players (hybrid STRATZ mode)
        if self.db.has_players():
            bfs_added = await self.discovery.discover_bfs_from_players(
                ctx.gv_id,
                active_gv_as_of=effective_start,
                stratz_gv_ids=stratz_gv_ids,
            )
            if bfs_added > 0:
                self._empty_bfs_streak = 0
            else:
                self._empty_bfs_streak += 1
            pending_count = self.db.count_pending_matches(retry_cooldown_seconds=cooldown)
            now_hist = self._clock()
            steam_hist_ready = (
                self._last_steam_history_at is None
                or (now_hist - self._last_steam_history_at) >= STEAM_HISTORY_INTERVAL_SECONDS
            )
            if (
                bfs_added == 0
                and self._empty_bfs_streak >= STEAM_HISTORY_MIN_EMPTY_BFS_STREAK
                and steam_hist_ready
                and pending_count < STEAM_HISTORY_PENDING_THRESHOLD
                and self.steam is not None
            ):
                await self.discovery.discover_steam_player_history(effective_start)
                self._last_steam_history_at = self._clock()

        pending_count = self.db.count_pending_matches(retry_cooldown_seconds=cooldown)
        if pending_count == 0:
            # 2. Backup seed from leaderboard tail (+ interval-gated Steam live seeds)
            await self.discovery.discover_leaderboard_tail()
            now_steam = self._clock()
            if self.steam is not None and (
                self._last_steam_live_discovery_at is None
                or (now_steam - self._last_steam_live_discovery_at)
                >= self.settings.steam_live_discovery_interval_seconds
            ):
                await self.discovery.discover_steam_live_seeds()
                self._last_steam_live_discovery_at = self._clock()
            await self.discovery.discover_bfs_from_players(
                ctx.gv_id,
                active_gv_as_of=effective_start,
                stratz_gv_ids=stratz_gv_ids,
            )
            pending_count = self.db.count_pending_matches(retry_cooldown_seconds=cooldown)

        return pending_count

    async def _maybe_fetch_opendota_for_missing_items(
        self,
        match_id: int,
        stratz_match: dict[str, Any],
        steam_match: dict[str, Any] | None,
        vocab: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Fetch OpenDota match details on demand when Steam finals hold key items omitted by STRATZ."""
        if steam_match is None:
            return None
        league_id = _parse_league_id(stratz_match.get("leagueId")) or _parse_league_id(
            steam_match.get("leagueid")
        )
        game_mode = str(stratz_match.get("gameMode") or "")
        if steam_match.get("game_mode") is not None:
            game_mode = STEAM_GAME_MODE_TO_NAME.get(int(steam_match["game_mode"]), game_mode)
        is_pro = (league_id is not None) and (game_mode == PRO_GAME_MODE)

        missing_ids = find_missing_key_items_from_finals(stratz_match, steam_match, vocab)
        if not missing_ids:
            return None
        if is_pro:
            if not self.opendota.rate_limiter.has_spare_capacity(
                min_day_remaining=100, min_minute_remaining=5
            ):
                return None
        else:
            # Avoid burning pub OpenDota quota solely for non-purchasable finals (shard, rapier, gem, moon shard)
            items_by_id = (vocab.get("items") or {}).get("by_id") or {}
            purchasable_missing = [
                iid
                for iid in missing_ids
                if str((items_by_id.get(str(iid)) or {}).get("short_name") or "")
                not in NON_PURCHASABLE_FINAL_SHORT_NAMES
            ]
            if not purchasable_missing:
                return None
            if self._pub_od_recovery_this_cycle >= PUB_OPENDOTA_RECOVERY_PER_CYCLE_CAP:
                return None
            if not self.opendota.rate_limiter.has_spare_capacity(
                min_day_remaining=400, min_minute_remaining=15
            ):
                return None
            self._pub_od_recovery_this_cycle += 1
        try:
            return await self.opendota.get_match(match_id)
        except (QuotaExhaustedError, OpenDotaTransientError, httpx.HTTPError) as exc:
            if _is_auth_error(exc):
                raise
            logger.debug(
                "Optional OpenDota new-item lookup skipped for match %d (is_pro=%s): %s",
                match_id,
                is_pro,
                exc,
            )
            return None

    async def _handle_match_payload(
        self,
        match_id: int,
        source: str,
        raw_match: dict[str, Any] | None,
        *,
        ctx: ActivePatchContext,
        limit: int | None,
        collected_so_far: int,
    ) -> tuple[int, int, int]:
        """Validate and persist one match outcome; return (collected_d, rejected_d, retried_d)."""
        allowed_gvs = ctx.stratz_gv_ids or (ctx.gv_id,)
        pre = prevalidate_stratz_match(
            raw_match,
            active_gv_id=ctx.gv_id,
            allowed_gv_ids=allowed_gvs,
            min_start_datetime=ctx.min_start_datetime,
            max_start_datetime=ctx.max_start_datetime,
            require_stratz_abilities=(self.steam is None),
            allow_pro_league_from_steam=(self.steam is not None and source in PRO_MATCH_SOURCES),
        )
        if not pre.valid or raw_match is None:
            if pre.retryable:
                max_attempts = _retry_max_attempts(source, pre.reason)
                new_status = self.db.mark_match_retry(
                    match_id, pre.reason or "retry", max_attempts=max_attempts
                )
                return (0, 1, 0) if new_status == "rejected" else (0, 0, 1)
            self.db.mark_match_rejected(match_id, pre.reason or "invalid")
            return 0, 1, 0

        steam_match: dict[str, Any] | None = None
        if self.steam is not None:
            seq_num = raw_match.get("sequenceNum")
            if not seq_num or int(seq_num) <= 0:
                new_status = self.db.mark_match_retry(
                    match_id,
                    "missing_steam_match",
                    max_attempts=_retry_max_attempts(source, "missing_steam_match"),
                )
                return (0, 1, 0) if new_status == "rejected" else (0, 0, 1)
            try:
                steam_map = await self.steam.get_matches_for_seq_nums(
                    {int(seq_num): match_id},
                    max_concurrency=self.settings.steam_match_concurrency,
                )
            except (
                QuotaExhaustedError,
                SteamTransientError,
                SteamAPIError,
                httpx.HTTPError,
            ) as exc:
                if _is_auth_error(exc):
                    raise
                logger.warning(
                    "Steam match enrichment failed for %d (%s); marking retryable",
                    match_id,
                    exc,
                )
                steam_map = {}
            steam_match = steam_map.get(match_id)
            if steam_match is None:
                new_status = self.db.mark_match_retry(
                    match_id,
                    "missing_steam_match",
                    max_attempts=_retry_max_attempts(source, "missing_steam_match"),
                )
                return (0, 1, 0) if new_status == "rejected" else (0, 0, 1)

        od_match = await self._maybe_fetch_opendota_for_missing_items(
            match_id, raw_match, steam_match, ctx.vocab
        )
        result = validate_and_transform_match(
            raw_match,
            active_gv_id=ctx.gv_id,
            active_gv_name=ctx.gv_name,
            source=source,
            vocab=ctx.vocab,
            steam_match=steam_match,
            opendota_match=od_match,
            allowed_gv_ids=allowed_gvs,
            min_start_datetime=ctx.min_start_datetime,
            max_start_datetime=ctx.max_start_datetime,
        )

        if result.valid and result.record is not None:
            self.db.mark_match_collected(match_id, ctx.gv_id, result.record)
            self.db.enqueue_players(result.player_steam_ids, source="match_bfs", priority=10)
            new_total = collected_so_far + 1
            logger.info(
                "Collected match %d (%s, is_pro=%s) [%d%s]",
                match_id,
                source,
                result.record["is_pro"],
                new_total,
                f"/{limit}" if limit else "",
            )
            return 1, 0, 0

        if result.retryable:
            max_attempts = _retry_max_attempts(source, result.reason)
            new_status = self.db.mark_match_retry(
                match_id, result.reason or "retry", max_attempts=max_attempts
            )
            logger.debug(
                "Retryable match %d (%s) -> %s",
                match_id,
                result.reason,
                new_status,
            )
            return (0, 1, 0) if new_status == "rejected" else (0, 0, 1)

        self.db.mark_match_rejected(match_id, result.reason or "invalid")
        logger.debug("Rejected match %d: %s", match_id, result.reason)
        return 0, 1, 0

    async def _fetch_and_process_single(
        self,
        match_id: int,
        source: str,
        *,
        ctx: ActivePatchContext,
        limit: int | None,
        collected_so_far: int,
        batch_gql_errors: int,
    ) -> tuple[int, int, int, int]:
        """Fetch one match via single GetMatch and return metric deltas + updated gql error streak."""
        assert self.stratz is not None
        try:
            raw_match = await self.stratz.get_match(match_id)
            next_gql_errors = 0
        except StratzGraphQLError as exc:
            next_gql_errors = batch_gql_errors + 1
            if _is_auth_error(exc) or next_gql_errors >= 3:
                raise
            new_status = self.db.mark_match_retry(
                match_id,
                "stratz_graphql_error",
                max_attempts=_retry_max_attempts(source, "stratz_graphql_error"),
            )
            logger.warning(
                "STRATZ GraphQL error on match %d -> %s: %s",
                match_id,
                new_status,
                exc,
            )
            return (
                (0, 1, 0, next_gql_errors)
                if new_status == "rejected"
                else (0, 0, 1, next_gql_errors)
            )

        c_d, r_d, rt_d = await self._handle_match_payload(
            match_id,
            source,
            raw_match,
            ctx=ctx,
            limit=limit,
            collected_so_far=collected_so_far,
        )
        return c_d, r_d, rt_d, next_gql_errors

    async def _process_chunk_sequential(
        self,
        chunk: list[tuple[int, str, int]],
        *,
        ctx: ActivePatchContext,
        limit: int | None,
        collected: int,
        rejected: int,
        retried: int,
        batch_gql_errors: int,
    ) -> tuple[int, int, int, int]:
        """Process a chunk via single-match GetMatch calls (1-item chunk or batch fallback)."""
        for match_id, source, _attempts in chunk:
            if self._stop_requested or (limit is not None and collected >= limit):
                break
            c_d, r_d, rt_d, batch_gql_errors = await self._fetch_and_process_single(
                match_id,
                source,
                ctx=ctx,
                limit=limit,
                collected_so_far=collected,
                batch_gql_errors=batch_gql_errors,
            )
            collected += c_d
            rejected += r_d
            retried += rt_d
        return collected, rejected, retried, batch_gql_errors

    async def _process_batch_chunk_results(
        self,
        chunk: list[tuple[int, str, int]],
        batch_matches: dict[int, dict[str, Any] | None],
        failed_ids: set[int],
        *,
        ctx: ActivePatchContext,
        limit: int | None,
        collected: int,
        rejected: int,
        retried: int,
        batch_gql_errors: int,
    ) -> tuple[int, int, int, int]:
        """Pre-validate STRATZ batch, enrich with Steam + OpenDota, and persist atomically."""
        to_collect: list[tuple[int, dict[str, Any]]] = []
        collect_logs: list[tuple[int, str, bool]] = []
        to_reject: list[tuple[int, str]] = []
        to_retry: list[tuple[int, str, int]] = []
        bfs_players: list[int] = []
        fallback_items: list[tuple[int, str, int]] = []
        prevalid_items: list[tuple[int, str, dict[str, Any]]] = []

        allowed_gvs = ctx.stratz_gv_ids or (ctx.gv_id,)

        for match_id, source, attempts in chunk:
            if match_id in failed_ids:
                fallback_items.append((match_id, source, attempts))
                continue
            raw_match = batch_matches.get(match_id)
            pre = prevalidate_stratz_match(
                raw_match,
                active_gv_id=ctx.gv_id,
                allowed_gv_ids=allowed_gvs,
                min_start_datetime=ctx.min_start_datetime,
                max_start_datetime=ctx.max_start_datetime,
                require_stratz_abilities=(self.steam is None),
                allow_pro_league_from_steam=(
                    self.steam is not None and source in PRO_MATCH_SOURCES
                ),
            )
            if not pre.valid or raw_match is None:
                if pre.retryable:
                    max_att = _retry_max_attempts(source, pre.reason)
                    to_retry.append((match_id, pre.reason or "retry", max_att))
                else:
                    to_reject.append((match_id, pre.reason or "invalid"))
                continue
            prevalid_items.append((match_id, source, raw_match))

        steam_by_mid: dict[int, dict[str, Any]] = {}
        steam_ready_items: list[tuple[int, str, dict[str, Any], dict[str, Any] | None]] = []
        if self.steam is not None and prevalid_items:
            seq_to_mid: dict[int, int] = {}
            with_seq: list[tuple[int, str, dict[str, Any]]] = []
            for match_id, source, raw_match in prevalid_items:
                seq_num = raw_match.get("sequenceNum")
                if not seq_num or int(seq_num) <= 0:
                    to_retry.append(
                        (
                            match_id,
                            "missing_steam_match",
                            _retry_max_attempts(source, "missing_steam_match"),
                        )
                    )
                else:
                    seq_to_mid[int(seq_num)] = match_id
                    with_seq.append((match_id, source, raw_match))

            if seq_to_mid:
                try:
                    steam_by_mid = await self.steam.get_matches_for_seq_nums(
                        seq_to_mid,
                        max_concurrency=self.settings.steam_match_concurrency,
                    )
                except (
                    QuotaExhaustedError,
                    SteamTransientError,
                    SteamAPIError,
                    httpx.HTTPError,
                ) as exc:
                    if _is_auth_error(exc):
                        raise
                    logger.warning(
                        "Steam batch enrichment failed for %d matches (%s); preserving STRATZ batch outcomes",
                        len(seq_to_mid),
                        exc,
                    )
                    steam_by_mid = {}

            for match_id, source, raw_match in with_seq:
                steam_m = steam_by_mid.get(match_id)
                if steam_m is None:
                    to_retry.append(
                        (
                            match_id,
                            "missing_steam_match",
                            _retry_max_attempts(source, "missing_steam_match"),
                        )
                    )
                else:
                    steam_ready_items.append((match_id, source, raw_match, steam_m))
        else:
            steam_ready_items = [(mid, src, raw_m, None) for mid, src, raw_m in prevalid_items]

        for match_id, source, raw_match, steam_match in steam_ready_items:
            od_match = await self._maybe_fetch_opendota_for_missing_items(
                match_id, raw_match, steam_match, ctx.vocab
            )
            result = validate_and_transform_match(
                raw_match,
                active_gv_id=ctx.gv_id,
                active_gv_name=ctx.gv_name,
                source=source,
                vocab=ctx.vocab,
                steam_match=steam_match,
                opendota_match=od_match,
                allowed_gv_ids=allowed_gvs,
                min_start_datetime=ctx.min_start_datetime,
                max_start_datetime=ctx.max_start_datetime,
            )
            if result.valid and result.record is not None:
                to_collect.append((match_id, result.record))
                collect_logs.append((match_id, source, bool(result.record["is_pro"])))
                bfs_players.extend(result.player_steam_ids)
            elif result.retryable:
                max_att = _retry_max_attempts(source, result.reason)
                to_retry.append((match_id, result.reason or "retry", max_att))
            else:
                to_reject.append((match_id, result.reason or "invalid"))

        retry_statuses = self.db.record_batch_results(
            game_version_id=ctx.gv_id,
            collected=to_collect,
            rejected=to_reject,
            retries=to_retry,
            bfs_player_ids=bfs_players,
        )

        for match_id, source, is_pro in collect_logs:
            collected += 1
            logger.info(
                "Collected match %d (%s, is_pro=%s) [%d%s]",
                match_id,
                source,
                is_pro,
                collected,
                f"/{limit}" if limit else "",
            )
        rejected += len(to_reject) + sum(1 for st in retry_statuses.values() if st == "rejected")
        retried += sum(1 for st in retry_statuses.values() if st == "pending")

        if fallback_items:
            collected, rejected, retried, batch_gql_errors = await self._process_chunk_sequential(
                fallback_items,
                ctx=ctx,
                limit=limit,
                collected=collected,
                rejected=rejected,
                retried=retried,
                batch_gql_errors=batch_gql_errors,
            )
        return collected, rejected, retried, batch_gql_errors

    async def _process_opendota_chunk(
        self,
        chunk: list[tuple[int, str, int]],
        *,
        ctx: ActivePatchContext,
        limit: int | None,
        collected: int,
        rejected: int,
        retried: int,
    ) -> tuple[int, int, int]:
        """Fetch parsed matches from OpenDota, batch-enrich with Steam, and persist atomically."""
        to_collect: list[tuple[int, dict[str, Any]]] = []
        collect_logs: list[tuple[int, str, bool]] = []
        to_reject: list[tuple[int, str]] = []
        to_retry: list[tuple[int, str, int]] = []
        bfs_players: list[int] = []
        prevalid_items: list[tuple[int, str, dict[str, Any]]] = []

        effective_min_start = max(ctx.as_of_datetime, ctx.min_start_datetime)

        for match_id, source, _attempts in chunk:
            if self._stop_requested:
                break
            if limit is not None and (collected + len(prevalid_items)) >= limit:
                break

            od_match = await self.opendota.get_match(match_id)
            pre = prevalidate_opendota_match(
                od_match,
                source=source,
                min_start_datetime=effective_min_start,
                max_start_datetime=ctx.max_start_datetime,
            )
            if not pre.valid or od_match is None:
                if pre.retryable:
                    max_att = _retry_max_attempts(source, pre.reason)
                    to_retry.append((match_id, pre.reason or "retry", max_att))
                else:
                    to_reject.append((match_id, pre.reason or "invalid"))
                continue
            prevalid_items.append((match_id, source, od_match))

        steam_by_mid: dict[int, dict[str, Any]] = {}
        if self.steam is not None and prevalid_items:
            seq_to_mid: dict[int, int] = {}
            for match_id, _source, od_match in prevalid_items:
                seq_num = od_match.get("match_seq_num")
                if seq_num and int(seq_num) > 0:
                    seq_to_mid[int(seq_num)] = match_id
            if seq_to_mid:
                try:
                    steam_by_mid = await self.steam.get_matches_for_seq_nums(
                        seq_to_mid,
                        max_concurrency=self.settings.steam_match_concurrency,
                    )
                except (
                    QuotaExhaustedError,
                    SteamTransientError,
                    SteamAPIError,
                    httpx.HTTPError,
                ) as exc:
                    if _is_auth_error(exc):
                        raise
                    logger.warning(
                        "Steam batch enrichment failed for %d OpenDota matches (%s); falling back to OpenDota stats",
                        len(seq_to_mid),
                        exc,
                    )
                    steam_by_mid = {}

        for match_id, source, od_match in prevalid_items:
            steam_match = steam_by_mid.get(match_id)
            result = validate_and_transform_opendota_match(
                od_match,
                active_gv_id=ctx.gv_id,
                active_gv_name=ctx.gv_name,
                source=source,
                vocab=ctx.vocab,
                steam_match=steam_match,
                min_start_datetime=effective_min_start,
                max_start_datetime=ctx.max_start_datetime,
            )
            if result.valid and result.record is not None:
                to_collect.append((match_id, result.record))
                collect_logs.append((match_id, source, bool(result.record["is_pro"])))
                bfs_players.extend(result.player_steam_ids)
            elif result.retryable:
                max_att = _retry_max_attempts(source, result.reason)
                to_retry.append((match_id, result.reason or "retry", max_att))
            else:
                to_reject.append((match_id, result.reason or "invalid"))

        retry_statuses = self.db.record_batch_results(
            game_version_id=ctx.gv_id,
            collected=to_collect,
            rejected=to_reject,
            retries=to_retry,
            bfs_player_ids=bfs_players,
        )

        for match_id, source, is_pro in collect_logs:
            collected += 1
            logger.info(
                "Collected match %d via OpenDota (%s, is_pro=%s) [%d%s]",
                match_id,
                source,
                is_pro,
                collected,
                f"/{limit}" if limit else "",
            )
        rejected += len(to_reject) + sum(1 for st in retry_statuses.values() if st == "rejected")
        retried += sum(1 for st in retry_statuses.values() if st == "pending")
        return collected, rejected, retried

    async def _flush_buffer_if_ready(
        self,
        ctx: ActivePatchContext,
        *,
        dry_run: bool,
        once: bool,
        no_upload: bool,
        hf_error_streak: int,
        error_backoff_seconds: float,
    ) -> tuple[int, int]:
        """Flush buffered matches to HF once ready, isolating transient HF errors with backoff."""
        if no_upload or self.db.count_buffered_matches(ctx.gv_id) < self.settings.batch_size:
            return 0, hf_error_streak
        try:
            await self.patch_manager.flush_buffer_for_patch(
                gv_id=ctx.gv_id,
                gv_name=ctx.gv_name,
                as_of_datetime=ctx.as_of_datetime,
                is_active_patch=True,
                limit=self.settings.batch_size,
            )
            return 1, 0
        except _HF_STORAGE_ERRORS as exc:
            if dry_run or once or is_hf_auth_error(exc):
                raise
            next_streak = hf_error_streak + 1
            base = max(1.0, float(error_backoff_seconds))
            sleep_for = min(300.0, base * (2 ** min(5, next_streak - 1)))
            logger.warning(
                "HF shard flush failed (%d consecutive, preserving %d buffered matches): %s; sleeping %.1fs",
                next_streak,
                self.db.count_buffered_matches(ctx.gv_id),
                exc,
                sleep_for,
            )
            await self._sleep_interruptible(sleep_for)
            return 0, next_streak

    async def _maybe_run_background_repair(
        self,
        ctx: ActivePatchContext | None,
        *,
        dry_run: bool,
        once: bool,
        no_upload: bool,
        max_opendota_calls: int,
        min_opendota_day_reserve: int,
        min_stratz_day_reserve: int = 1500,
        respect_interval: bool = True,
    ) -> None:
        if (
            ctx is None
            or not self.settings.enable_shard_repair
            or dry_run
            or once
            or no_upload
            or self._stop_requested
        ):
            return
        now = self._clock()
        if (
            respect_interval
            and self._last_repair_at is not None
            and (now - self._last_repair_at) < REPAIR_BACKGROUND_INTERVAL_SECONDS
        ):
            return
        has_stratz = self.stratz is not None and self.stratz.rate_limiter.has_spare_capacity(
            min_day_remaining=min_stratz_day_reserve, min_minute_remaining=10
        )
        has_od = self.opendota.rate_limiter.has_spare_capacity(
            min_day_remaining=min_opendota_day_reserve, min_minute_remaining=8
        )
        if not has_stratz and not has_od:
            return
        self._last_repair_at = now
        try:
            await self._repairer.repair_step(
                ctx,
                max_opendota_calls=max_opendota_calls,
                max_shards=1,
                min_opendota_day_reserve=min_opendota_day_reserve,
                min_stratz_day_reserve=min_stratz_day_reserve,
            )
        except (
            QuotaExhaustedError,
            StratzGraphQLError,
            StratzTransientError,
            OpenDotaTransientError,
            *_HF_STORAGE_ERRORS,
        ) as exc:
            if _is_auth_error(exc):
                raise
            logger.warning("Background shard repair slice skipped (%s)", exc)

    async def run(
        self,
        *,
        limit: int | None = None,
        dry_run: bool = False,
        once: bool = False,
        no_upload: bool = False,
        idle_sleep_seconds: float = 30.0,
        error_backoff_seconds: float = 10.0,
    ) -> RunSummary:
        ctx: ActivePatchContext | None = None
        collected = 0
        rejected = 0
        retried = 0
        flushed_shards = 0
        empty_cycles = 0
        consecutive_errors = 0
        hf_error_streak = 0

        while not self._stop_requested:
            if limit is not None and collected >= limit:
                break
            self._pub_od_recovery_this_cycle = 0

            try:
                if ctx is None or self.patch_manager.should_check_patch(
                    self.settings.patch_check_interval_seconds
                ):
                    initial_sync = ctx is None
                    ctx = await self.patch_manager.sync_patch(skip_hf_upload=no_upload)
                    if initial_sync:
                        logger.info(
                            "Collector active on patch %s (gv=%d, asOf=%d, backend=%s, valve_ahead=%s, steam=%s), dry_run=%s, limit=%s",
                            ctx.gv_name,
                            ctx.gv_id,
                            ctx.as_of_datetime,
                            "opendota" if self.stratz is None else "hybrid",
                            ctx.valve_ahead,
                            self.steam is not None,
                            dry_run,
                            limit,
                        )
                    elif ctx.switched:
                        self._last_pro_discovery_at = None
                        self._last_explorer_pro_discovery_at = None
                        self._last_public_discovery_at = None
                        self._last_steam_live_discovery_at = None
                        self._last_opendota_live_discovery_at = None
                        self._last_steam_history_at = None
                        self._last_repair_at = None
                        self._empty_bfs_streak = 0
                        logger.info(
                            "Switched cleanly to new patch %s (gv=%d)",
                            ctx.gv_name,
                            ctx.gv_id,
                        )

                await self._ensure_queue_has_matches(ctx)
                default_cap = OPENDOTA_FETCH_CAP if self.stratz is None else STRATZ_FETCH_CAP
                fetch_cap = (
                    default_cap if limit is None else min(default_cap, max(1, limit - collected))
                )
                batch = self.db.pop_pending_matches(
                    limit=fetch_cap,
                    retry_cooldown_seconds=self.settings.match_retry_cooldown_seconds,
                )

                if not batch:
                    consecutive_errors = 0
                    empty_cycles += 1
                    logger.info("No pending matches available (cycle %d)", empty_cycles)
                    if once or (dry_run and empty_cycles >= 3):
                        break
                    await self._sleep_interruptible(idle_sleep_seconds)
                    continue

                empty_cycles = 0
                if self.stratz is None:
                    collected, rejected, retried = await self._process_opendota_chunk(
                        batch,
                        ctx=ctx,
                        limit=limit,
                        collected=collected,
                        rejected=rejected,
                        retried=retried,
                    )
                else:
                    batch_gql_errors = 0
                    for start_i in range(0, len(batch), STRATZ_MATCH_BATCH_SIZE):
                        if self._stop_requested or (limit is not None and collected >= limit):
                            break
                        chunk = batch[start_i : start_i + STRATZ_MATCH_BATCH_SIZE]
                        if len(chunk) == 1:
                            (
                                collected,
                                rejected,
                                retried,
                                batch_gql_errors,
                            ) = await self._process_chunk_sequential(
                                chunk,
                                ctx=ctx,
                                limit=limit,
                                collected=collected,
                                rejected=rejected,
                                retried=retried,
                                batch_gql_errors=batch_gql_errors,
                            )
                            continue

                        try:
                            batch_res = await self.stratz.get_matches_batch(
                                [mid for mid, _src, _att in chunk]
                            )
                        except (
                            StratzBatchFallbackError,
                            StratzGraphQLError,
                            StratzTransientError,
                            httpx.HTTPError,
                        ) as exc:
                            if _is_auth_error(exc):
                                raise
                            logger.info(
                                "Batch GetMatches fallback to single GetMatch (%d matches): %s",
                                len(chunk),
                                exc,
                            )
                            (
                                collected,
                                rejected,
                                retried,
                                batch_gql_errors,
                            ) = await self._process_chunk_sequential(
                                chunk,
                                ctx=ctx,
                                limit=limit,
                                collected=collected,
                                rejected=rejected,
                                retried=retried,
                                batch_gql_errors=batch_gql_errors,
                            )
                            continue

                        batch_gql_errors = 0
                        (
                            collected,
                            rejected,
                            retried,
                            batch_gql_errors,
                        ) = await self._process_batch_chunk_results(
                            chunk,
                            batch_res.matches,
                            batch_res.failed_ids,
                            ctx=ctx,
                            limit=limit,
                            collected=collected,
                            rejected=rejected,
                            retried=retried,
                            batch_gql_errors=batch_gql_errors,
                        )

                fl_delta, hf_error_streak = await self._flush_buffer_if_ready(
                    ctx,
                    dry_run=dry_run,
                    once=once,
                    no_upload=no_upload,
                    hf_error_streak=hf_error_streak,
                    error_backoff_seconds=error_backoff_seconds,
                )
                flushed_shards += fl_delta
                await self._maybe_run_background_repair(
                    ctx,
                    dry_run=dry_run,
                    once=once,
                    no_upload=no_upload,
                    max_opendota_calls=60,
                    min_opendota_day_reserve=500,
                    respect_interval=True,
                )
                consecutive_errors = 0
                if once:
                    break

            except QuotaExhaustedError as exc:
                logger.warning("Quota exhausted: %s", exc)
                if dry_run or once:
                    break
                if exc.limiter_name == "stratz":
                    await self._maybe_run_background_repair(
                        ctx,
                        dry_run=dry_run,
                        once=once,
                        no_upload=no_upload,
                        max_opendota_calls=250,
                        min_opendota_day_reserve=200,
                        respect_interval=False,
                    )
                sleep_for = min(3600.0, max(60.0, exc.retry_after_seconds))
                logger.info("Sleeping %.0fs until quota recovers", sleep_for)
                await self._sleep_interruptible(sleep_for)

            except (
                StratzGraphQLError,
                StratzTransientError,
                OpenDotaTransientError,
                SteamTransientError,
                SteamAPIError,
                httpx.HTTPError,
            ) as exc:
                if _is_auth_error(exc):
                    raise
                consecutive_errors += 1
                if once:
                    logger.error("Collector failed in --once mode: %s", exc)
                    raise
                base = max(0.01, float(error_backoff_seconds))
                sleep_for = min(300.0, base * (2 ** min(5, consecutive_errors - 1)))
                logger.warning(
                    "Transient collector error (%d consecutive): %s; sleeping %.1fs",
                    consecutive_errors,
                    exc,
                    sleep_for,
                )
                await self._sleep_interruptible(sleep_for)

        if (
            dry_run
            and not no_upload
            and ctx is not None
            and self.db.count_buffered_matches(ctx.gv_id) > 0
        ):
            await self.patch_manager.flush_buffer_for_patch(
                gv_id=ctx.gv_id,
                gv_name=ctx.gv_name,
                as_of_datetime=ctx.as_of_datetime,
                is_active_patch=True,
            )
            flushed_shards += 1

        stats = self.db.stats()
        return RunSummary(
            gv_id=ctx.gv_id if ctx is not None else -1,
            gv_name=ctx.gv_name if ctx is not None else "",
            collected=collected,
            rejected=rejected,
            retried=retried,
            flushed_shards=flushed_shards,
            stats=stats,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="d2oracle-collector",
        description="Collect Dota 2 Immortal & Pro matches for d2oracle.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Collect a small real batch (default --limit 20), pack Parquet, and upload to HF.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after collecting N valid matches (defaults to 20 under --dry-run).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Execute a single discovery + collection pass and exit.",
    )
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help="Skip uploading buffered shards to Hugging Face (useful for local debugging).",
    )
    return parser


async def _run_from_args(args: argparse.Namespace) -> int:
    settings = CollectorSettings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    limit = args.limit
    if args.dry_run and limit is None:
        limit = 20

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
            stratz_rl = build_stratz_rate_limiter(
                rps=settings.stratz_rps_limit,
                rpm=settings.stratz_rpm_limit,
                rph=settings.stratz_rph_limit,
                rpd=settings.stratz_rpd_limit,
            )
            stratz = StratzClient(
                token=settings.stratz_token.get_secret_value(),
                rate_limiter=stratz_rl,
                http_client=http_client,
            )
        opendota = OpenDotaClient(
            rate_limiter=od_rl,
            http_client=http_client,
            api_key=settings.opendota_api_key.get_secret_value() if has_od_key else None,
        )
        steam: SteamClient | None = None
        if settings.steam_api_key is not None:
            steam_rl = build_steam_rate_limiter(
                rps=settings.steam_rps_limit,
                rpm=settings.steam_rpm_limit,
                rpd=settings.steam_rpd_limit,
            )
            steam = SteamClient(
                api_key=settings.steam_api_key.get_secret_value(),
                rate_limiter=steam_rl,
                http_client=http_client,
            )
        else:
            logger.warning(
                "STEAM_API_KEY is not set; running without Steam enrichment, live seeds, or match history discovery"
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
        discovery = DiscoveryEngine(
            db=db,
            stratz=stratz,
            opendota=opendota,
            steam=steam,
            public_min_delay_seconds=settings.public_match_min_delay_seconds,
            public_max_delay_seconds=settings.public_match_max_delay_seconds,
            pro_min_delay_seconds=settings.pro_match_min_delay_seconds,
            bfs_batch_size=settings.player_bfs_batch_size,
            bfs_cooldown_seconds=settings.player_bfs_cooldown_seconds,
            bfs_max_age_seconds=settings.player_bfs_max_age_seconds,
        )
        runner = CollectorRunner(
            settings=settings,
            db=db,
            stratz=stratz,
            opendota=opendota,
            hf_storage=hf_storage,
            patch_manager=patch_manager,
            discovery=discovery,
            steam=steam,
        )

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, runner.request_stop)

        try:
            summary = await runner.run(
                limit=limit,
                dry_run=args.dry_run,
                once=args.once,
                no_upload=args.no_upload,
            )
            logger.info(
                "Finished run: patch=%s(gv=%d) collected=%d rejected=%d retried=%d flushed_shards=%d stats=%s",
                summary.gv_name,
                summary.gv_id,
                summary.collected,
                summary.rejected,
                summary.retried,
                summary.flushed_shards,
                summary.stats,
            )
        finally:
            db.close()

    return 0


def cli(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return asyncio.run(_run_from_args(args))


if __name__ == "__main__":
    sys.exit(cli())
