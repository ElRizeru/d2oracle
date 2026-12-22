"""Match and player discovery from Steam Live, OpenDota, STRATZ BFS, and leaderboard tail."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from collector.clients.opendota import OpenDotaClient, OpenDotaTransientError
from collector.clients.steam import SteamAPIError, SteamClient, SteamTransientError
from collector.clients.stratz import StratzClient
from collector.db import CollectorDB
from collector.rate_limit import QuotaExhaustedError
from collector.validator import _parse_league_id
from shared.constants import (
    LEADERBOARD_DIVISIONS,
    MIN_DURATION_SECONDS,
    RANKED_LOBBY_TYPE_ID,
    STEAM_ANONYMOUS_ACCOUNT_ID,
    VALID_PUB_GAME_MODES,
)

logger = logging.getLogger(__name__)
DEFAULT_BFS_MAX_AGE_SECONDS: int = 0  # 0 = entire active patch since active_gv_as_of
MIN_PUBLIC_AVG_RANK_TIER: int = 80
PRO_OVERLAP_LOOKBACK_SECONDS: int = 14400
PRO_FALLBACK_DURATION_SECONDS: int = 2400
STEAM_HISTORY_MIN_PLAYER_PRIORITY: int = 10
STEAM_HISTORY_BATCH_SIZE: int = 5
STEAM_HISTORY_MIN_DELAY_SECONDS: int = 5400
LIVE_LEAGUE_DELAY_SECONDS: int = (
    3300  # ~55m: let live pro match finish & STRATZ parse before 1st fetch
)
LIVE_RANKED_DELAY_SECONDS: int = 4500  # ~75m: let top live ranked match finish & STRATZ parse


class DiscoveryEngine:
    """Coordinates Immortal & Pro match discovery across Steam, OpenDota, and STRATZ."""

    def __init__(
        self,
        *,
        db: CollectorDB,
        stratz: StratzClient | None = None,
        opendota: OpenDotaClient,
        steam: SteamClient | None = None,
        public_min_delay_seconds: int = 3600,
        public_max_delay_seconds: int = 10800,
        pro_min_delay_seconds: int = 1800,
        bfs_batch_size: int = 10,
        bfs_cooldown_seconds: int = 14400,
        bfs_max_age_seconds: int = DEFAULT_BFS_MAX_AGE_SECONDS,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.db = db
        self.stratz = stratz
        self.opendota = opendota
        self.steam = steam
        self.public_min_delay_seconds = public_min_delay_seconds
        self.public_max_delay_seconds = public_max_delay_seconds
        self.pro_min_delay_seconds = pro_min_delay_seconds
        self.bfs_batch_size = bfs_batch_size
        self.bfs_cooldown_seconds = bfs_cooldown_seconds
        self.bfs_max_age_seconds = max(0, int(bfs_max_age_seconds))
        self._wall_clock = wall_clock

    async def discover_steam_live_seeds(self) -> int:
        """Seed active high-MMR ranked and pro players + delayed match IDs from Steam live endpoints."""
        if self.steam is None:
            return 0

        player_ids: set[int] = set()
        ranked_match_ids: set[int] = set()
        league_match_ids: set[int] = set()
        try:
            top_games = await self.steam.get_top_live_games(partner=0)
            for game in top_games:
                lobby = game.get("lobby_type")
                league = int(game.get("league_id") or 0)
                if lobby != RANKED_LOBBY_TYPE_ID and league <= 0:
                    continue
                mid = int(game.get("match_id") or 0)
                if mid > 0:
                    if league > 0:
                        league_match_ids.add(mid)
                    elif lobby == RANKED_LOBBY_TYPE_ID:
                        ranked_match_ids.add(mid)
                for p in game.get("players") or []:
                    if not isinstance(p, dict):
                        continue
                    aid = int(p.get("account_id") or 0)
                    if 0 < aid != STEAM_ANONYMOUS_ACCOUNT_ID:
                        player_ids.add(aid)
        except (QuotaExhaustedError, SteamTransientError, SteamAPIError, httpx.HTTPError) as exc:
            if isinstance(exc, SteamAPIError) and (
                "HTTP 401" in str(exc) or "HTTP 403" in str(exc)
            ):
                raise
            logger.warning("Steam GetTopLiveGame failed: %s", exc)

        try:
            league_games = await self.steam.get_live_league_games()
            for game in league_games:
                mid = int(game.get("match_id") or 0)
                lid = int(game.get("league_id") or 0)
                if mid > 0 and lid > 0:
                    league_match_ids.add(mid)
                for p in game.get("players") or []:
                    if not isinstance(p, dict):
                        continue
                    if p.get("team") not in (None, 0, 1):
                        continue
                    aid = int(p.get("account_id") or 0)
                    if 0 < aid != STEAM_ANONYMOUS_ACCOUNT_ID:
                        player_ids.add(aid)
        except (QuotaExhaustedError, SteamTransientError, SteamAPIError, httpx.HTTPError) as exc:
            if isinstance(exc, SteamAPIError) and (
                "HTTP 401" in str(exc) or "HTTP 403" in str(exc)
            ):
                raise
            logger.warning("Steam GetLiveLeagueGames failed: %s", exc)

        inserted = self.db.enqueue_players(sorted(player_ids), source="steam_live", priority=15)
        league_inserted = 0
        if league_match_ids:
            league_inserted = self.db.enqueue_matches(
                [(mid, "steam_live_league") for mid in sorted(league_match_ids)],
                delay_seconds=LIVE_LEAGUE_DELAY_SECONDS,
            )
        ranked_inserted = 0
        if ranked_match_ids:
            ranked_inserted = self.db.enqueue_matches(
                [(mid, "steam_live_ranked") for mid in sorted(ranked_match_ids - league_match_ids)],
                delay_seconds=LIVE_RANKED_DELAY_SECONDS,
            )
        if player_ids or league_match_ids or ranked_match_ids:
            logger.info(
                "Steam live discovery: found=%d unique_players (enqueued=%d), "
                "league_matches=%d (enqueued=%d, delayed=%dm), ranked_matches=%d (enqueued=%d)",
                len(player_ids),
                inserted,
                len(league_match_ids),
                league_inserted,
                LIVE_LEAGUE_DELAY_SECONDS // 60,
                len(ranked_match_ids),
                ranked_inserted,
            )
        return inserted

    async def discover_opendota_live_seeds(self) -> int:
        """Seed top Watch-tab ranked & pro league matches + players from OpenDota /live."""
        try:
            live_games = await self.opendota.get_live_games()
        except (QuotaExhaustedError, OpenDotaTransientError, httpx.HTTPError) as exc:
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403):
                raise
            logger.warning("Skipping OpenDota /live: %s", exc)
            return 0

        if not live_games:
            return 0

        player_ids: set[int] = set()
        league_match_ids: set[int] = set()
        ranked_match_ids: set[int] = set()
        for game in live_games:
            if not isinstance(game, dict):
                continue
            lobby = game.get("lobby_type")
            league = int(game.get("league_id") or 0)
            is_league = league > 0
            is_top_ranked = lobby == RANKED_LOBBY_TYPE_ID
            if not is_league and not is_top_ranked:
                continue
            mid = int(game.get("match_id") or 0)
            if mid > 0:
                if is_league:
                    league_match_ids.add(mid)
                else:
                    ranked_match_ids.add(mid)
            for p in game.get("players") or []:
                if not isinstance(p, dict):
                    continue
                aid = int(p.get("account_id") or 0)
                if 0 < aid != STEAM_ANONYMOUS_ACCOUNT_ID:
                    player_ids.add(aid)

        players_inserted = self.db.enqueue_players(
            sorted(player_ids), source="opendota_live", priority=15
        )
        league_inserted = (
            self.db.enqueue_matches(
                [(mid, "opendota_live_league") for mid in sorted(league_match_ids)],
                delay_seconds=LIVE_LEAGUE_DELAY_SECONDS,
            )
            if league_match_ids
            else 0
        )
        ranked_inserted = (
            self.db.enqueue_matches(
                [
                    (mid, "opendota_live_ranked")
                    for mid in sorted(ranked_match_ids - league_match_ids)
                ],
                delay_seconds=LIVE_RANKED_DELAY_SECONDS,
            )
            if ranked_match_ids
            else 0
        )
        if players_inserted or league_inserted or ranked_inserted:
            logger.info(
                "OpenDota live discovery: players=%d (enqueued=%d), league=%d (enqueued=%d), ranked=%d (enqueued=%d)",
                len(player_ids),
                players_inserted,
                len(league_match_ids),
                league_inserted,
                len(ranked_match_ids),
                ranked_inserted,
            )
        return league_inserted + ranked_inserted

    async def discover_opendota_explorer_pro_matches(self, active_gv_as_of: int) -> int:
        """Backfill recent league Captains Mode matches via OpenDota SQL Explorer (1 request)."""
        try:
            rows = await self.opendota.get_explorer_league_matches(
                since_start_time=active_gv_as_of, limit=200
            )
        except (QuotaExhaustedError, OpenDotaTransientError, httpx.HTTPError) as exc:
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403):
                raise
            logger.warning("Skipping OpenDota explorer proMatches: %s", exc)
            return 0

        if not rows:
            return 0

        now_ts = int(self._wall_clock())
        candidates: list[tuple[int, str]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            mid = int(row.get("match_id") or 0)
            st = int(row.get("start_time") or 0)
            dur = int(row.get("duration") or 0)
            lid = int(row.get("leagueid") or 0)
            if mid <= 0 or lid <= 0 or dur < MIN_DURATION_SECONDS or st < active_gv_as_of:
                continue
            end_time = st + (dur if dur > 0 else PRO_FALLBACK_DURATION_SECONDS)
            if self.pro_min_delay_seconds > 0 and (now_ts - end_time) < self.pro_min_delay_seconds:
                continue
            candidates.append((mid, "opendota_explorer_pro"))

        inserted = self.db.enqueue_matches(candidates)
        if inserted:
            logger.info(
                "OpenDota explorer pro discovery: scanned=%d enqueued=%d", len(rows), inserted
            )
        return inserted

    async def discover_public_seeds(self, active_gv_as_of: int) -> int:
        """Seed Immortal ranked matches from OpenDota publicMatches?min_rank=80 offset 1-3h back."""
        try:
            head_page = await self.opendota.get_public_matches(min_rank=MIN_PUBLIC_AVG_RANK_TIER)
        except (QuotaExhaustedError, OpenDotaTransientError, httpx.HTTPError) as exc:
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403):
                raise
            logger.warning("Skipping OpenDota publicMatches: %s", exc)
            return 0

        if not head_page:
            return 0

        latest_ts = max(int(m.get("start_time") or 0) for m in head_page)
        latest_id = max(int(m.get("match_id") or 0) for m in head_page)
        if latest_id <= 0:
            return 0

        raw_cursor = self.db.get_meta("opendota_public_cursor")
        cursor = int(raw_cursor) if raw_cursor else max(1, latest_id - 220_000)

        page: list[dict[str, Any]] = []
        for _ in range(3):
            try:
                page = await self.opendota.get_public_matches(
                    min_rank=MIN_PUBLIC_AVG_RANK_TIER, less_than_match_id=cursor
                )
            except (QuotaExhaustedError, OpenDotaTransientError, httpx.HTTPError) as exc:
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (
                    401,
                    403,
                ):
                    raise
                logger.warning("OpenDota paused during publicMatches offset: %s", exc)
                return 0
            if not page:
                cursor = max(1, latest_id - 220_000)
                break

            page_newest_ts = max(int(m.get("start_time") or 0) for m in page)
            age_sec = latest_ts - page_newest_ts
            if age_sec < self.public_min_delay_seconds:
                # Too fresh for STRATZ parsing; step back further
                step = max(100_000, int((self.public_min_delay_seconds - age_sec + 1800) * 60))
                cursor = max(1, min(int(m["match_id"]) for m in page) - step)
                continue
            break

        if not page:
            return 0

        candidates: list[tuple[int, str]] = []
        oldest_ts = latest_ts
        oldest_id = cursor
        for m in page:
            mid = int(m.get("match_id") or 0)
            st = int(m.get("start_time") or 0)
            dur = int(m.get("duration") or 0)
            lobby = m.get("lobby_type")
            raw_rank_tier = m.get("avg_rank_tier")
            try:
                rank_tier_ok = (
                    raw_rank_tier is not None and int(raw_rank_tier) >= MIN_PUBLIC_AVG_RANK_TIER
                )
            except (TypeError, ValueError):
                rank_tier_ok = False
            oldest_ts = min(oldest_ts, st)
            if mid > 0:
                oldest_id = min(oldest_id, mid)
            if (
                mid > 0
                and lobby == RANKED_LOBBY_TYPE_ID
                and rank_tier_ok
                and dur >= MIN_DURATION_SECONDS
                and st >= active_gv_as_of
                and (latest_ts - st) >= self.public_min_delay_seconds
            ):
                candidates.append((mid, "opendota_public"))

        # Reset cursor back to the 1-3h window once we drift too far back or before patch start
        if oldest_ts < active_gv_as_of or (latest_ts - oldest_ts) > max(
            86400, self.public_max_delay_seconds * 4
        ):
            next_cursor = max(1, latest_id - 220_000)
        else:
            next_cursor = oldest_id
        self.db.set_meta("opendota_public_cursor", str(next_cursor))

        inserted = self.db.enqueue_matches(candidates)
        logger.info(
            "Public seed discovery: scanned=%d filtered=%d enqueued=%d",
            len(page),
            len(candidates),
            inserted,
        )
        return inserted

    async def discover_pro_matches(self, active_gv_as_of: int, *, max_pages: int = 2) -> int:
        """Discover tournament pro matches >= active_gv_as_of from OpenDota proMatches."""
        raw_newest = self.db.get_meta("opendota_pro_newest_id")
        known_newest = int(raw_newest) if raw_newest else 0
        now_ts = int(self._wall_clock())

        less_than_id: int | None = None
        newest_seen = known_newest
        newest_seen_start_time = 0
        candidates: list[tuple[int, str]] = []
        hit_patch_start = False
        reached_watermark = known_newest == 0
        overlap_pages_after_watermark = 0
        aborted_early = False

        for _ in range(max_pages):
            try:
                page = await self.opendota.get_pro_matches(less_than_match_id=less_than_id)
            except QuotaExhaustedError:
                if candidates:
                    self.db.enqueue_matches(candidates)
                raise
            except (OpenDotaTransientError, httpx.HTTPError) as exc:
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (
                    401,
                    403,
                ):
                    raise
                logger.warning("Skipping OpenDota proMatches: %s", exc)
                aborted_early = True
                break
            if not page:
                reached_watermark = True
                break

            crossed_watermark_this_page = False
            page_min_start_ts: int | None = None
            for m in page:
                mid = int(m.get("match_id") or 0)
                st = int(m.get("start_time") or 0)
                dur = int(m.get("duration") or 0)
                has_league = _parse_league_id(m.get("leagueid")) is not None

                if st > 0:
                    newest_seen_start_time = max(newest_seen_start_time, st)
                    page_min_start_ts = (
                        st if page_min_start_ts is None else min(page_min_start_ts, st)
                    )

                if known_newest and 0 < mid <= known_newest:
                    reached_watermark = True
                    crossed_watermark_this_page = True

                if st < active_gv_as_of:
                    hit_patch_start = True
                    continue

                # Enforce parse delay against match end time so longer pro matches aren't fetched too early
                end_time = st + (dur if dur > 0 else PRO_FALLBACK_DURATION_SECONDS)
                if (
                    self.pro_min_delay_seconds > 0
                    and (now_ts - end_time) < self.pro_min_delay_seconds
                ):
                    continue

                if mid > newest_seen:
                    newest_seen = mid
                if mid > 0 and has_league and dur >= MIN_DURATION_SECONDS:
                    candidates.append((mid, "opendota_pro"))

            valid_ids = [int(m["match_id"]) for m in page if m.get("match_id")]
            if not valid_ids:
                break
            min_page_id = min(valid_ids)
            less_than_id = min_page_id
            if hit_patch_start or min_page_id <= 1:
                break

            if known_newest > 0 and reached_watermark:
                overlap_floor_ts = max(
                    active_gv_as_of,
                    newest_seen_start_time - PRO_OVERLAP_LOOKBACK_SECONDS,
                )
                if page_min_start_ts is not None and page_min_start_ts < overlap_floor_ts:
                    break
                if not crossed_watermark_this_page:
                    overlap_pages_after_watermark += 1
                    if overlap_pages_after_watermark >= 1:
                        break

        if (
            newest_seen > known_newest
            and not aborted_early
            and (reached_watermark or hit_patch_start)
        ):
            self.db.set_meta("opendota_pro_newest_id", str(newest_seen))

        if hit_patch_start:
            self.db.set_meta("opendota_pro_backfill_done", "1")
        elif not aborted_early:
            if (
                self.db.get_meta("opendota_pro_backfill_cursor") is None
                and less_than_id is not None
            ):
                self.db.set_meta("opendota_pro_backfill_cursor", str(less_than_id))

            if self.db.get_meta("opendota_pro_backfill_done") != "1" and known_newest > 0:
                # Historical backfill: page backwards towards patch start
                raw_backfill = self.db.get_meta("opendota_pro_backfill_cursor")
                backfill_cursor = int(raw_backfill) if raw_backfill else less_than_id
                for _ in range(max_pages):
                    try:
                        page = await self.opendota.get_pro_matches(
                            less_than_match_id=backfill_cursor
                        )
                    except QuotaExhaustedError:
                        if candidates:
                            self.db.enqueue_matches(candidates)
                        raise
                    except (OpenDotaTransientError, httpx.HTTPError) as exc:
                        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (
                            401,
                            403,
                        ):
                            raise
                        logger.warning("OpenDota paused during proMatches backfill: %s", exc)
                        break
                    if not page:
                        self.db.set_meta("opendota_pro_backfill_done", "1")
                        break

                    page_hit_start = False
                    for m in page:
                        mid = int(m.get("match_id") or 0)
                        st = int(m.get("start_time") or 0)
                        dur = int(m.get("duration") or 0)
                        has_league = _parse_league_id(m.get("leagueid")) is not None
                        if st < active_gv_as_of:
                            page_hit_start = True
                            continue
                        end_time = st + (dur if dur > 0 else PRO_FALLBACK_DURATION_SECONDS)
                        if (
                            self.pro_min_delay_seconds > 0
                            and (now_ts - end_time) < self.pro_min_delay_seconds
                        ):
                            continue
                        if mid > 0 and has_league and dur >= MIN_DURATION_SECONDS:
                            candidates.append((mid, "opendota_pro"))

                    valid_ids = [int(m["match_id"]) for m in page if m.get("match_id")]
                    if not valid_ids:
                        self.db.set_meta("opendota_pro_backfill_done", "1")
                        break
                    min_page_id = min(valid_ids)
                    backfill_cursor = min_page_id
                    if page_hit_start or min_page_id <= 1:
                        self.db.set_meta("opendota_pro_backfill_done", "1")
                        break
                    self.db.set_meta("opendota_pro_backfill_cursor", str(backfill_cursor))

        inserted = self.db.enqueue_matches(candidates)
        if inserted:
            logger.info("Pro match discovery: enqueued=%d", inserted)
        return inserted

    async def discover_bfs_from_players(
        self,
        active_gv_id: int,
        active_gv_as_of: int = 0,
        *,
        stratz_gv_ids: Sequence[int] | None = None,
    ) -> int:
        """Run one 10-player aliased STRATZ BFS batch for the full patch duration."""
        if self.stratz is None:
            return 0
        batch = self.db.pop_players_for_bfs(
            limit=self.bfs_batch_size,
            cooldown_seconds=self.bfs_cooldown_seconds,
        )
        if not batch:
            return 0

        player_ids = [sid for sid, _ in batch]
        watermarks = dict(batch)
        now_ts = int(self._wall_clock())
        min_start_ts = (
            max(int(active_gv_as_of or 0), now_ts - self.bfs_max_age_seconds)
            if self.bfs_max_age_seconds > 0
            else int(active_gv_as_of or 0)
        )

        gv_arg: int | Sequence[int] = (
            stratz_gv_ids[0]
            if stratz_gv_ids and len(stratz_gv_ids) == 1
            else (list(stratz_gv_ids) if stratz_gv_ids else int(active_gv_id))
        )

        bfs_take = 100
        matches_by_player = await self.stratz.get_players_matches(
            player_ids,
            gv_arg,
            take=bfs_take,
            start_datetime=min_start_ts if min_start_ts > 0 else None,
        )

        to_enqueue: list[tuple[int, str]] = []
        fetched_updates: list[tuple[int, int | None]] = []
        empty_demote_ids: list[int] = []
        for sid in player_ids:
            matches = matches_by_player.get(sid) or []
            if not matches:
                empty_demote_ids.append(sid)
            prev_watermark = watermarks.get(sid)
            max_id = prev_watermark
            for m in matches:
                mid = m.get("id")
                if mid is None:
                    continue
                mid_int = int(mid)
                if max_id is None or mid_int > max_id:
                    max_id = mid_int
                if "parsedDateTime" in m and m.get("parsedDateTime") is None:
                    continue
                if "startDateTime" in m:
                    st = int(m.get("startDateTime") or 0)
                    if st > 0 and min_start_ts > 0 and st < min_start_ts:
                        continue
                dur = int(m.get("durationSeconds") or 0)
                mode = str(m.get("gameMode") or "")
                if dur >= MIN_DURATION_SECONDS and mode in VALID_PUB_GAME_MODES:
                    to_enqueue.append((mid_int, "bfs"))
            fetched_updates.append((sid, max_id))

        self.db.mark_players_fetched_batch(fetched_updates, empty_demote_ids=empty_demote_ids)

        inserted = self.db.enqueue_matches(to_enqueue)
        logger.info(
            "BFS discovery: polled=%d players, matched=%d, enqueued=%d",
            len(player_ids),
            len(to_enqueue),
            inserted,
        )
        return inserted

    async def discover_steam_player_history(
        self,
        active_gv_as_of: int = 0,
        *,
        player_ids: list[int] | None = None,
    ) -> int:
        """Fallback player history discovery via Steam GetMatchHistory."""
        if self.steam is None:
            return 0

        if player_ids is None:
            # Restrict Steam history fallback strictly to confirmed Immortal players (priority >= 10),
            # because GetMatchHistory has no bracketIds: [8] server-side filter.
            batch = self.db.pop_players_for_bfs(
                limit=min(self.bfs_batch_size, STEAM_HISTORY_BATCH_SIZE),
                cooldown_seconds=self.bfs_cooldown_seconds,
                min_priority=STEAM_HISTORY_MIN_PLAYER_PRIORITY,
            )
            if not batch:
                return 0
            target_players = [sid for sid, _ in batch]
            watermarks: dict[int, int | None] = dict(batch)
            mark_fetched = True
        else:
            target_players = [int(sid) for sid in player_ids if sid and int(sid) > 0]
            watermarks = {}
            mark_fetched = False

        if not target_players:
            return 0

        now_ts = int(self._wall_clock())
        min_delay = (
            min(self.public_min_delay_seconds, 2400)
            if self.stratz is None
            else max(self.public_min_delay_seconds, STEAM_HISTORY_MIN_DELAY_SECONDS)
        )
        # Steam heavily rate-limits concurrent GetMatchHistory bursts (HTTP 429); serialize gently.
        sem = asyncio.Semaphore(1)

        async def _fetch_one(sid: int) -> tuple[int, list[dict[str, Any]]]:
            async with sem:
                matches = await self.steam.get_match_history(account_id=sid, matches_requested=25)
                return sid, matches

        to_enqueue: list[tuple[int, str]] = []
        fetched_updates: list[tuple[int, int | None]] = []
        empty_demote_ids: list[int] = []

        raw_results = await asyncio.gather(
            *(_fetch_one(sid) for sid in target_players),
            return_exceptions=True,
        )
        for res in raw_results:
            if isinstance(res, BaseException):
                if isinstance(res, (asyncio.CancelledError, QuotaExhaustedError)):
                    raise res
                if isinstance(res, SteamAPIError) and (
                    "HTTP 401" in str(res) or "HTTP 403" in str(res)
                ):
                    raise res
                logger.warning("Steam GetMatchHistory fallback failed for player: %s", res)
                continue
            sid, matches = res
            if not matches:
                empty_demote_ids.append(sid)
            max_id = watermarks.get(sid)
            for m in matches:
                raw_mid = m.get("match_id")
                if raw_mid is None:
                    continue
                mid_int = int(raw_mid)
                if max_id is None or mid_int > max_id:
                    max_id = mid_int
                st = int(m.get("start_time") or 0)
                lobby = m.get("lobby_type")
                if lobby != RANKED_LOBBY_TYPE_ID:
                    continue
                if active_gv_as_of > 0 and st < active_gv_as_of:
                    continue
                if (now_ts - st) < min_delay:
                    continue
                to_enqueue.append((mid_int, "steam_history"))
            fetched_updates.append((sid, max_id))

        if mark_fetched and fetched_updates:
            self.db.mark_players_fetched_batch(fetched_updates, empty_demote_ids=empty_demote_ids)

        inserted = self.db.enqueue_matches(to_enqueue)
        if to_enqueue:
            logger.info(
                "Steam history fallback: polled=%d players, matched=%d, enqueued=%d",
                len(target_players),
                len(to_enqueue),
                inserted,
            )
        return inserted

    async def discover_leaderboard_tail(self) -> int:
        """Seed fallback Immortal players from the lower tail of regional leaderboards."""
        if self.stratz is None:
            return 0
        raw = self.db.get_meta("leaderboard_cursors")
        state: dict[str, Any] = (
            json.loads(raw)
            if raw
            else {
                "div_idx": 0,
                "skips": dict.fromkeys(LEADERBOARD_DIVISIONS, 4500),
            }
        )
        div_idx = int(state.get("div_idx") or 0) % len(LEADERBOARD_DIVISIONS)
        division = LEADERBOARD_DIVISIONS[div_idx]
        skips: dict[str, int] = dict(state.get("skips") or {})
        skip = int(skips.get(division, 4500))

        players = await self.stratz.get_leaderboard_players(division, skip=skip, take=100)
        if not players and skip > 500:
            skips[division] = max(0, skip - 1000)
        elif players:
            # Move slightly up/down tail on next visit to avoid scanning identical slice
            next_skip = skip - 100 if skip >= 200 else 4500
            skips[division] = next_skip

        state["div_idx"] = (div_idx + 1) % len(LEADERBOARD_DIVISIONS)
        state["skips"] = skips
        self.db.set_meta("leaderboard_cursors", json.dumps(state))

        inserted = self.db.enqueue_players(players, source="leaderboard_tail", priority=0)
        logger.info(
            "Leaderboard tail seed (%s skip=%d): fetched=%d enqueued=%d",
            division,
            skip,
            len(players),
            inserted,
        )
        return inserted
