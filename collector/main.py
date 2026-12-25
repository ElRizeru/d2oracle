"""Main orchestration loop for the d2oracle match collector."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx
from huggingface_hub.errors import (
    EntryNotFoundError,
    HfHubHTTPError,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
)

from collector.cli import build_arg_parser, cli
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
from collector.ingestion import (
    PUB_OPENDOTA_RECOVERY_PER_CYCLE_CAP,
    MatchIngestionMixin,
    _is_auth_error,
    _retry_max_attempts,
)
from collector.patch_manager import ActivePatchContext, PatchManager
from collector.rate_limit import QuotaExhaustedError
from collector.repair import ShardRepairer
from shared.valve_datafeed import ValveDatafeedTransientError

__all__ = [
    "OPENDOTA_EXPLORER_PRO_INTERVAL_SECONDS",
    "OPENDOTA_FETCH_CAP",
    "PUBLIC_DISCOVERY_PENDING_THRESHOLD",
    "PUB_OPENDOTA_RECOVERY_PER_CYCLE_CAP",
    "REPAIR_BACKGROUND_INTERVAL_SECONDS",
    "STEAM_HISTORY_INTERVAL_SECONDS",
    "STEAM_HISTORY_MIN_EMPTY_BFS_STREAK",
    "STEAM_HISTORY_PENDING_THRESHOLD",
    "STRATZ_FETCH_CAP",
    "STRATZ_MATCH_BATCH_SIZE",
    "CollectorRunner",
    "RunSummary",
    "_is_auth_error",
    "_retry_max_attempts",
    "build_arg_parser",
    "cli",
]

logger = logging.getLogger("d2oracle.collector")
STRATZ_MATCH_BATCH_SIZE: int = 20
STRATZ_FETCH_CAP: int = 40
OPENDOTA_FETCH_CAP: int = 20
PUBLIC_DISCOVERY_PENDING_THRESHOLD: int = 15
STEAM_HISTORY_PENDING_THRESHOLD: int = 5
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


class CollectorRunner(MatchIngestionMixin):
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
        stop_event: asyncio.Event | None = None,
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
        self._stop_event = stop_event if stop_event is not None else asyncio.Event()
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

    async def _try_steam_live_discovery(self) -> None:
        try:
            await self.discovery.discover_steam_live_seeds()
        except QuotaExhaustedError as exc:
            logger.warning("Steam live discovery skipped (quota): %s", exc)
        except (SteamTransientError, SteamAPIError, httpx.HTTPError) as exc:
            if _is_auth_error(exc):
                raise
            logger.warning("Steam live discovery skipped (transient error): %s", exc)
        else:
            self._last_steam_live_discovery_at = self._clock()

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
            await self._try_steam_live_discovery()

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
        cap = PUBLIC_DISCOVERY_PENDING_THRESHOLD

        pending_count = self.db.count_pending_matches(retry_cooldown_seconds=cooldown, cap=cap)
        await self._run_periodic_discovery(ctx, pending_count=pending_count)
        if pending_count >= cap:
            return pending_count

        pending_count = self.db.count_pending_matches(retry_cooldown_seconds=cooldown, cap=cap)
        if pending_count >= cap:
            return pending_count

        if not self.db.has_players() and self.steam is not None:
            await self._try_steam_live_discovery()

        if self.stratz is None:
            if self.db.has_players() and self.steam is not None:
                now_hist = self._clock()
                steam_hist_ready = (
                    self._last_steam_history_at is None
                    or (now_hist - self._last_steam_history_at) >= 60.0
                )
                if steam_hist_ready:
                    hist_added = await self.discovery.discover_steam_player_history(effective_start)
                    self._last_steam_history_at = self._clock()
                    if hist_added > 0:
                        pending_count = min(cap, pending_count + hist_added)
            return pending_count

        # 1. Snowball BFS from already known Immortal players (hybrid STRATZ mode)
        if self.db.has_players():
            bfs_added = await self.discovery.discover_bfs_from_players(
                ctx.gv_id,
                active_gv_as_of=effective_start,
                stratz_gv_ids=stratz_gv_ids,
            )
            if bfs_added > 0:
                self._empty_bfs_streak = 0
                pending_count = min(cap, pending_count + bfs_added)
            else:
                self._empty_bfs_streak += 1
                now_hist = self._clock()
                steam_hist_ready = (
                    self._last_steam_history_at is None
                    or (now_hist - self._last_steam_history_at) >= STEAM_HISTORY_INTERVAL_SECONDS
                )
                if (
                    self._empty_bfs_streak >= STEAM_HISTORY_MIN_EMPTY_BFS_STREAK
                    and steam_hist_ready
                    and pending_count < STEAM_HISTORY_PENDING_THRESHOLD
                    and self.steam is not None
                ):
                    hist_added = await self.discovery.discover_steam_player_history(effective_start)
                    self._last_steam_history_at = self._clock()
                    if hist_added > 0:
                        pending_count = min(cap, pending_count + hist_added)

        if pending_count == 0:
            # 2. Backup seed from leaderboard tail (+ interval-gated Steam live seeds)
            await self.discovery.discover_leaderboard_tail()
            now_steam = self._clock()
            if self.steam is not None and (
                self._last_steam_live_discovery_at is None
                or (now_steam - self._last_steam_live_discovery_at)
                >= self.settings.steam_live_discovery_interval_seconds
            ):
                await self._try_steam_live_discovery()
            bfs_added = await self.discovery.discover_bfs_from_players(
                ctx.gv_id,
                active_gv_as_of=effective_start,
                stratz_gv_ids=stratz_gv_ids,
            )
            if bfs_added > 0:
                pending_count = min(cap, pending_count + bfs_added)

        return pending_count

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

            except asyncio.CancelledError:
                if self._stop_requested:
                    break
                raise

            except QuotaExhaustedError as exc:
                logger.warning("Quota exhausted: %s", exc)
                if dry_run or once:
                    break
                sleep_for = min(3600.0, max(60.0, exc.retry_after_seconds))
                if exc.limiter_name == "stratz":
                    repair_started_at = self._clock()
                    await self._maybe_run_background_repair(
                        ctx,
                        dry_run=dry_run,
                        once=once,
                        no_upload=no_upload,
                        max_opendota_calls=250,
                        min_opendota_day_reserve=200,
                        respect_interval=False,
                    )
                    repair_elapsed = max(0.0, self._clock() - repair_started_at)
                    sleep_for = max(0.0, sleep_for - repair_elapsed)
                if sleep_for > 0.0:
                    logger.info("Sleeping %.0fs until quota recovers", sleep_for)
                    await self._sleep_interruptible(sleep_for)

            except (
                StratzGraphQLError,
                StratzTransientError,
                OpenDotaTransientError,
                SteamTransientError,
                SteamAPIError,
                ValveDatafeedTransientError,
                *_HF_STORAGE_ERRORS,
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


if __name__ == "__main__":
    sys.exit(cli())
