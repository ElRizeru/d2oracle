"""Match and batch ingestion, Steam/OpenDota enrichment, and atomic persistence."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import httpx

from collector.clients.hf_storage import is_hf_auth_error
from collector.clients.opendota import OpenDotaTransientError
from collector.clients.steam import SteamAPIError, SteamTransientError
from collector.clients.stratz import StratzGraphQLError
from collector.patch_manager import ActivePatchContext
from collector.rate_limit import QuotaExhaustedError
from collector.validator import (
    find_missing_key_items_from_finals,
    prevalidate_stratz_match,
    validate_and_transform_match,
)
from collector.validator_common import _parse_league_id
from collector.validator_opendota import (
    prevalidate_opendota_match,
    validate_and_transform_opendota_match,
)
from shared.constants import (
    NON_PURCHASABLE_FINAL_SHORT_NAMES,
    PRO_GAME_MODE,
    PRO_MATCH_SOURCES,
    STEAM_GAME_MODE_TO_NAME,
)

if TYPE_CHECKING:
    from collector.clients.opendota import OpenDotaClient
    from collector.clients.steam import SteamClient
    from collector.clients.stratz import StratzClient
    from collector.config import CollectorSettings
    from collector.db import CollectorDB

logger = logging.getLogger("d2oracle.collector")
PUB_OPENDOTA_RECOVERY_PER_CYCLE_CAP: int = 12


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


class MatchIngestionMixin:
    """Match and batch ingestion methods mixed into CollectorRunner."""

    settings: CollectorSettings
    db: CollectorDB
    stratz: StratzClient | None
    opendota: OpenDotaClient
    steam: SteamClient | None
    _stop_requested: bool
    _pub_od_recovery_this_cycle: int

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
                except QuotaExhaustedError:
                    if to_reject or to_retry:
                        self.db.record_batch_results(
                            game_version_id=ctx.gv_id,
                            collected=[],
                            rejected=to_reject,
                            retries=to_retry,
                            bfs_player_ids=[],
                        )
                    raise
                except (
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
