"""Unit tests for Steam, OpenDota, and STRATZ discovery sources using respx-mocked APIs."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest
import respx

from collector.clients.opendota import OpenDotaClient
from collector.clients.steam import SteamClient
from collector.clients.stratz import StratzClient
from collector.db import CollectorDB
from collector.discovery import DiscoveryEngine
from collector.rate_limit import (
    QuotaExhaustedError,
    build_opendota_rate_limiter,
    build_steam_rate_limiter,
    build_stratz_rate_limiter,
)
from shared.constants import (
    OPENDOTA_API_URL,
    STEAM_ANONYMOUS_ACCOUNT_ID,
    STEAM_API_BASE_URL,
    STRATZ_GRAPHQL_URL,
)


async def test_public_seeds_filters_ranked_delay_and_patch_cutoff(tmp_path: Path) -> None:
    db = CollectorDB(tmp_path / "disc.sqlite3")
    now_ts = 1794600000
    patch_as_of = now_ts - 86400

    def public_handler(request: httpx.Request) -> httpx.Response:
        lt = request.url.params.get("less_than_match_id")
        if lt is None:
            return httpx.Response(
                200,
                json=[
                    {
                        "match_id": 9088800000,
                        "start_time": now_ts,
                        "duration": 2000,
                        "lobby_type": 7,
                    }
                ],
                headers={
                    "X-Rate-Limit-Remaining-Minute": "58",
                    "X-Rate-Limit-Remaining-Day": "2900",
                },
            )
        assert lt == "9088580000"
        return httpx.Response(
            200,
            json=[
                # Valid ranked Immortal match (avg_rank_tier >= 80) 2h ago
                {
                    "match_id": 9088570000,
                    "start_time": now_ts - 7200,
                    "duration": 1800,
                    "lobby_type": 7,
                    "avg_rank_tier": 80,
                },
                # avg_rank_tier < 80 -> excluded before match_queue
                {
                    "match_id": 9088569996,
                    "start_time": now_ts - 7250,
                    "duration": 1800,
                    "lobby_type": 7,
                    "avg_rank_tier": 75,
                },
                # Missing avg_rank_tier -> excluded before match_queue
                {
                    "match_id": 9088569995,
                    "start_time": now_ts - 7260,
                    "duration": 1800,
                    "lobby_type": 7,
                },
                # Non-ranked lobby_type == 0 -> excluded
                {
                    "match_id": 9088569999,
                    "start_time": now_ts - 7300,
                    "duration": 1800,
                    "lobby_type": 0,
                    "avg_rank_tier": 80,
                },
                # Too short -> excluded
                {
                    "match_id": 9088569998,
                    "start_time": now_ts - 7400,
                    "duration": 600,
                    "lobby_type": 7,
                    "avg_rank_tier": 80,
                },
                # Before patch -> excluded
                {
                    "match_id": 9088569997,
                    "start_time": patch_as_of - 10,
                    "duration": 2200,
                    "lobby_type": 7,
                    "avg_rank_tier": 80,
                },
            ],
            headers={"X-Rate-Limit-Remaining-Minute": "57", "X-Rate-Limit-Remaining-Day": "2899"},
        )

    with respx.mock:
        respx.get(f"{OPENDOTA_API_URL}/publicMatches").mock(side_effect=public_handler)

        async with httpx.AsyncClient() as client:
            od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            eng = DiscoveryEngine(db=db, stratz=stratz, opendota=od)
            enqueued = await eng.discover_public_seeds(patch_as_of)

    assert enqueued == 1
    assert [m[0] for m in db.pop_pending_matches()] == [9088570000]
    db.close()


async def test_pro_matches_does_not_skip_too_fresh_match_on_watermark(tmp_path: Path) -> None:
    db = CollectorDB(tmp_path / "pro.sqlite3")
    now_ts = int(time.time())
    patch_as_of = now_ts - 86400

    with respx.mock:
        respx.get(f"{OPENDOTA_API_URL}/proMatches").mock(
            return_value=httpx.Response(
                200,
                json=[
                    # Ended only 1200s ago (< 1800s delay after match END): must NOT enqueue or advance watermark
                    {
                        "match_id": 900010,
                        "start_time": now_ts - 3600,
                        "duration": 2400,
                        "leagueid": 123,
                    },
                    # Missing duration -> fallback +2400s -> ended 1200s ago (< 1800s): must NOT enqueue
                    {"match_id": 900008, "start_time": now_ts - 3600, "leagueid": 123},
                    # Ready pro match: started 5400s ago, duration 2400s -> ended 3000s ago (>= 1800s)
                    {
                        "match_id": 900005,
                        "start_time": now_ts - 5400,
                        "duration": 2400,
                        "leagueid": 123,
                    },
                ],
            )
        )
        async with httpx.AsyncClient() as client:
            od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            eng = DiscoveryEngine(
                db=db,
                stratz=stratz,
                opendota=od,
                pro_min_delay_seconds=1800,
                wall_clock=lambda: float(now_ts),
            )
            enqueued = await eng.discover_pro_matches(patch_as_of, max_pages=1)

    assert enqueued == 1
    assert db.get_meta("opendota_pro_newest_id") == "900005"
    assert db.pop_pending_matches()[0][:2] == (900005, "opendota_pro")
    db.close()


async def test_pro_watermark_overlap_catches_concurrent_long_match_and_guards_max_pages_gap(
    tmp_path: Path,
) -> None:
    db = CollectorDB(tmp_path / "pro_overlap.sqlite3")
    now_ts = 1796000000
    patch_as_of = now_ts - 86400
    # Suppose shorter match 900200 already set known_newest=900200
    db.set_meta("opendota_pro_newest_id", "900200")
    db.set_meta("opendota_pro_backfill_done", "1")
    db.enqueue_matches([(900200, "opendota_pro")])

    # Concurrent 90-minute match 900150 (id < known_newest!) finished later and now appears on overlap page
    def overlap_handler(request: httpx.Request) -> httpx.Response:
        lt = request.url.params.get("less_than_match_id")
        if lt is None:
            return httpx.Response(
                200,
                json=[
                    {
                        "match_id": 900250,
                        "start_time": now_ts - 6000,
                        "duration": 1800,
                        "leagueid": 55,
                    },
                    {
                        "match_id": 900200,
                        "start_time": now_ts - 6600,
                        "duration": 1500,
                        "leagueid": 55,
                    },
                ],
            )
        if lt == "900200":
            return httpx.Response(
                200,
                json=[
                    {
                        "match_id": 900150,
                        "start_time": now_ts - 8000,
                        "duration": 5400,
                        "leagueid": 55,
                    },
                ],
            )
        return httpx.Response(200, json=[])

    with respx.mock:
        respx.get(f"{OPENDOTA_API_URL}/proMatches").mock(side_effect=overlap_handler)
        async with httpx.AsyncClient() as client:
            od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            eng = DiscoveryEngine(
                db=db,
                stratz=stratz,
                opendota=od,
                pro_min_delay_seconds=1800,
                wall_clock=lambda: float(now_ts),
            )
            enqueued = await eng.discover_pro_matches(patch_as_of, max_pages=3)

    assert enqueued == 2  # 900250 and late-finishing 900150!
    assert db.get_meta("opendota_pro_newest_id") == "900250"
    assert sorted(m[0] for m in db.pop_pending_matches()) == [900150, 900200, 900250]

    # Now simulate max_pages hit BEFORE reaching known_newest=900250 -> must NOT advance watermark past gap
    def gap_handler(request: httpx.Request) -> httpx.Response:
        lt = request.url.params.get("less_than_match_id")
        if lt is None:
            return httpx.Response(
                200,
                json=[
                    {
                        "match_id": 900900,
                        "start_time": now_ts - 5000,
                        "duration": 1800,
                        "leagueid": 55,
                    }
                ],
            )
        return httpx.Response(
            200,
            json=[
                {"match_id": 900800, "start_time": now_ts - 5200, "duration": 1800, "leagueid": 55}
            ],
        )

    with respx.mock:
        respx.get(f"{OPENDOTA_API_URL}/proMatches").mock(side_effect=gap_handler)
        async with httpx.AsyncClient() as client:
            od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            eng = DiscoveryEngine(
                db=db,
                stratz=stratz,
                opendota=od,
                pro_min_delay_seconds=1800,
                wall_clock=lambda: float(now_ts),
            )
            enqueued_gap = await eng.discover_pro_matches(patch_as_of, max_pages=2)

    assert enqueued_gap == 2
    assert db.get_meta("opendota_pro_newest_id") == "900250"  # NOT advanced to 900900 across gap!
    db.close()


async def test_steam_history_restricts_to_high_priority_immortals_and_handles_opendota_transient(
    tmp_path: Path,
) -> None:
    import collector.clients.opendota as od_mod

    db = CollectorDB(tmp_path / "prio_gate.sqlite3")
    now_ts = 1796000000
    patch_as_of = now_ts - 86400
    # Seed low-priority unverified players (priority 0 & 1) and one confirmed Immortal (priority 10)
    db.enqueue_players([1001], source="leaderboard_tail", priority=0)
    db.enqueue_players([1002], source="demoted", priority=1)
    db.enqueue_players([2001], source="match_bfs", priority=10)

    polled_accounts: list[int] = []

    def steam_hist_handler(request: httpx.Request) -> httpx.Response:
        aid = int(request.url.params["account_id"])
        polled_accounts.append(aid)
        return httpx.Response(
            200,
            json={
                "result": {
                    "status": 1,
                    "matches": [
                        {"match_id": 9100001, "start_time": now_ts - 6000, "lobby_type": 7},
                        # Too recent (< 90m) to avoid STRATZ not_found waste
                        {"match_id": 9100002, "start_time": now_ts - 4000, "lobby_type": 7},
                    ],
                }
            },
        )

    orig_wait = od_mod.wait_exponential_jitter
    od_mod.wait_exponential_jitter = lambda **kwargs: orig_wait(multiplier=0.001, max=0.001)
    try:
        with respx.mock:
            respx.get(f"{STEAM_API_BASE_URL}/IDOTA2Match_570/GetMatchHistory/v1/").mock(
                side_effect=steam_hist_handler
            )
            respx.get(f"{OPENDOTA_API_URL}/publicMatches").mock(
                return_value=httpx.Response(503, text="upstream down")
            )
            respx.get(f"{OPENDOTA_API_URL}/proMatches").mock(
                return_value=httpx.Response(200, text="<html>not json</html>")
            )

            async with httpx.AsyncClient() as client:
                od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
                stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
                steam = SteamClient(
                    "steam_tok",
                    build_steam_rate_limiter(rps=20, rpm=600, rpd=90000),
                    http_client=client,
                )
                eng = DiscoveryEngine(
                    db=db,
                    stratz=stratz,
                    opendota=od,
                    steam=steam,
                    wall_clock=lambda: float(now_ts),
                )

                # First call polls ONLY priority >= 10 player 2001 (never 1001 or 1002!)
                added = await eng.discover_steam_player_history(patch_as_of)
                assert added == 1
                assert polled_accounts == [2001]

                # Second call finds no eligible priority >= 10 players -> returns 0 without polling 1001/1002
                added_2 = await eng.discover_steam_player_history(patch_as_of)
                assert added_2 == 0
                assert polled_accounts == [2001]

                # OpenDota 503 and malformed JSON (JSONDecodeError -> OpenDotaTransientError) propagate
                # so CallerRunner._run_periodic_discovery avoids advancing cooldowns on failure.
                from collector.clients.opendota import OpenDotaTransientError

                with pytest.raises(OpenDotaTransientError):
                    await eng.discover_public_seeds(patch_as_of)
                with pytest.raises(OpenDotaTransientError):
                    await eng.discover_pro_matches(patch_as_of)
    finally:
        od_mod.wait_exponential_jitter = orig_wait
    db.close()


async def test_bfs_batched_aliases_exclude_all_pick_and_playback_data(tmp_path: Path) -> None:
    db = CollectorDB(tmp_path / "bfs.sqlite3")
    db.enqueue_players([111, 222], source="match_bfs", priority=10)
    captured_queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_queries.append(body["query"])
        return httpx.Response(
            200,
            json={
                "data": {
                    "p0": {
                        "matches": [
                            {"id": 7001, "durationSeconds": 2000, "gameMode": "ALL_PICK_RANKED"},
                            {"id": 7002, "durationSeconds": 2000, "gameMode": "ALL_PICK"},
                        ]
                    },
                    "p1": {
                        "matches": [
                            {"id": 7003, "durationSeconds": 2200, "gameMode": "CAPTAINS_MODE"},
                        ]
                    },
                }
            },
        )

    with respx.mock:
        respx.post(STRATZ_GRAPHQL_URL).mock(side_effect=handler)
        async with httpx.AsyncClient() as client:
            od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            eng = DiscoveryEngine(db=db, stratz=stratz, opendota=od)
            enqueued = await eng.discover_bfs_from_players(190)

    assert enqueued == 2
    assert "playbackData" not in captured_queries[0]
    assert "p0: player(steamAccountId: 111)" in captured_queries[0]
    assert "p1: player(steamAccountId: 222)" in captured_queries[0]
    queued_ids = sorted(m[0] for m in db.pop_pending_matches())
    assert queued_ids == [7001, 7003]
    db.close()


async def test_leaderboard_tail_cycles_divisions_and_adapts_skip(tmp_path: Path) -> None:
    db = CollectorDB(tmp_path / "lb.sqlite3")
    with respx.mock:
        route = respx.post(STRATZ_GRAPHQL_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "data": {"leaderboard": {"season": {"players": [{"steamAccountId": 5001}]}}}
                    },
                ),
                httpx.Response(200, json={"data": {"leaderboard": {"season": {"players": []}}}}),
            ]
        )
        async with httpx.AsyncClient() as client:
            od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            eng = DiscoveryEngine(db=db, stratz=stratz, opendota=od)
            c1 = await eng.discover_leaderboard_tail()
            c2 = await eng.discover_leaderboard_tail()

    assert route.call_count == 2
    payload = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert "($skip: Long, $take: Long)" in payload["query"]
    assert "($skip: Int" not in payload["query"]
    assert payload["variables"] == {"skip": 4500, "take": 100}
    assert c1 == 1
    assert c2 == 0
    cursors = json.loads(db.get_meta("leaderboard_cursors") or "{}")
    assert cursors["skips"]["EUROPE"] == 4400
    assert cursors["skips"]["AMERICAS"] == 3500
    db.close()


async def test_public_seeds_uses_min_rank_80_and_bfs_skips_prepatch_or_unparsed(
    tmp_path: Path,
) -> None:
    db = CollectorDB(tmp_path / "disc_filters.sqlite3")
    now_ts = 1794860000
    patch_as_of = now_ts - 30 * 86400
    db.enqueue_players([999], source="match_bfs", priority=10)
    captured_params: dict[str, str] = {}
    captured_gql: dict[str, object] = {}

    def public_handler(request: httpx.Request) -> httpx.Response:
        captured_params.update(dict(request.url.params))
        return httpx.Response(200, json=[])

    def bfs_handler(request: httpx.Request) -> httpx.Response:
        captured_gql.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "data": {
                    "p0": {
                        "matches": [
                            {
                                "id": 8001,
                                "durationSeconds": 2000,
                                "gameMode": "ALL_PICK_RANKED",
                                "startDateTime": now_ts - 3600,
                                "parsedDateTime": now_ts - 1200,
                            },
                            {
                                "id": 8002,
                                "durationSeconds": 2000,
                                "gameMode": "ALL_PICK_RANKED",
                                "startDateTime": now_ts - 3600,
                                "parsedDateTime": None,
                            },
                            {
                                "id": 8003,
                                "durationSeconds": 2000,
                                "gameMode": "ALL_PICK_RANKED",
                                "startDateTime": patch_as_of - 500,
                                "parsedDateTime": patch_as_of - 100,
                            },
                            # Within patch and older than 14 days -> kept when bfs_max_age_seconds=0
                            {
                                "id": 8004,
                                "durationSeconds": 2000,
                                "gameMode": "ALL_PICK_RANKED",
                                "startDateTime": now_ts - 15 * 86400,
                                "parsedDateTime": now_ts - 15 * 86400 + 500,
                            },
                        ]
                    }
                }
            },
        )

    with respx.mock:
        respx.get(f"{OPENDOTA_API_URL}/publicMatches").mock(side_effect=public_handler)
        respx.post(STRATZ_GRAPHQL_URL).mock(side_effect=bfs_handler)
        async with httpx.AsyncClient() as client:
            od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            eng = DiscoveryEngine(
                db=db,
                stratz=stratz,
                opendota=od,
                wall_clock=lambda: float(now_ts),
            )
            await eng.discover_public_seeds(patch_as_of)
            enqueued = await eng.discover_bfs_from_players(190, active_gv_as_of=patch_as_of)

    assert captured_params.get("min_rank") == "80"
    assert "startDateTime: $since" in str(captured_gql.get("query") or "")
    assert captured_gql.get("variables") == {"gv": 190, "since": patch_as_of}
    assert enqueued == 2
    assert sorted(m[0] for m in db.pop_pending_matches()) == [8001, 8004]
    db.close()


async def test_bfs_queries_entire_patch_and_discovers_prior_matches(tmp_path: Path) -> None:
    db = CollectorDB(tmp_path / "disc_take.sqlite3")
    now_ts = 1794860000
    patch_as_of = now_ts - 30 * 86400
    queries: list[str] = []

    def bfs_handler(request: httpx.Request) -> httpx.Response:
        q = str(json.loads(request.content.decode("utf-8"))["query"])
        queries.append(q)
        return httpx.Response(
            200,
            json={
                "data": {
                    "p0": {
                        "matches": [
                            {
                                "id": 8800,
                                "startDateTime": now_ts - 7200,
                                "parsedDateTime": now_ts - 3600,
                                "durationSeconds": 2000,
                                "gameMode": "ALL_PICK_RANKED",
                            }
                        ]
                    }
                }
            },
        )

    db.enqueue_players([901], source="match_bfs", priority=10)
    with respx.mock:
        respx.post(STRATZ_GRAPHQL_URL).mock(side_effect=bfs_handler)
        async with httpx.AsyncClient() as client:
            od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            eng = DiscoveryEngine(
                db=db, stratz=stratz, opendota=od, wall_clock=lambda: float(now_ts)
            )
            await eng.discover_bfs_from_players(190, active_gv_as_of=patch_as_of)

            # Force cooldown expiry on already-fetched player 901 -> re-poll still uses take: 100 for full patch
            db.mark_players_fetched_batch([(901, 8800)])
            db._conn.execute(
                "UPDATE players_queue SET last_fetched_at = last_fetched_at - 15000 WHERE steam_account_id = 901"
            )
            db._conn.commit()
            await eng.discover_bfs_from_players(190, active_gv_as_of=patch_as_of)

    assert len(queries) == 2
    assert "take: 100" in queries[0]
    assert "take: 100" in queries[1]
    db.close()


async def test_pro_matches_backfills_historical_to_patch_start(tmp_path: Path) -> None:
    db = CollectorDB(tmp_path / "pro_backfill.sqlite3")
    now_ts = 1794860000
    patch_as_of = now_ts - 10000

    def pro_handler(request: httpx.Request) -> httpx.Response:
        lt = request.url.params.get("less_than_match_id")
        if lt is None:
            return httpx.Response(
                200,
                json=[
                    {
                        "match_id": 900500,
                        "start_time": now_ts - 3600,
                        "duration": 2200,
                        "leagueid": 10,
                    }
                ],
            )
        if lt == "900500":
            return httpx.Response(
                200,
                json=[
                    {
                        "match_id": 900400,
                        "start_time": now_ts - 5000,
                        "duration": 2100,
                        "leagueid": 10,
                    }
                ],
            )
        if lt == "900400":
            return httpx.Response(
                200,
                json=[
                    {
                        "match_id": 900300,
                        "start_time": now_ts - 9000,
                        "duration": 2000,
                        "leagueid": 10,
                    },
                    {
                        "match_id": 900100,
                        "start_time": patch_as_of - 1000,
                        "duration": 2300,
                        "leagueid": 10,
                    },
                ],
            )
        return httpx.Response(200, json=[])

    with respx.mock:
        respx.get(f"{OPENDOTA_API_URL}/proMatches").mock(side_effect=pro_handler)
        async with httpx.AsyncClient() as client:
            od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            eng = DiscoveryEngine(db=db, stratz=stratz, opendota=od)

            # First run: forward scan discovers 900500, sets known_newest=900500
            e1 = await eng.discover_pro_matches(patch_as_of, max_pages=1)
            assert e1 == 1
            assert db.get_meta("opendota_pro_newest_id") == "900500"
            assert db.get_meta("opendota_pro_backfill_done") is None

            # Second run: backfill pages backwards from 900500 to patch_as_of
            e2 = await eng.discover_pro_matches(patch_as_of, max_pages=5)
            assert e2 == 2  # 900400 and 900300 (900100 is before patch_as_of)
            assert db.get_meta("opendota_pro_backfill_done") == "1"

    all_queued = sorted(m[0] for m in db.pop_pending_matches())
    assert all_queued == [900300, 900400, 900500]
    db.close()


async def test_steam_live_seeds_multi_gv_bfs_and_steam_history_fallback(tmp_path: Path) -> None:
    db = CollectorDB(tmp_path / "steam_disc.sqlite3")
    now_ts = 1795043000
    patch_as_of = 1795035000
    bfs_payloads: list[dict[str, object]] = []

    def stratz_bfs_handler(request: httpx.Request) -> httpx.Response:
        bfs_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "data": {
                    "p0": {
                        "matches": [
                            {
                                "id": 9096010,
                                "durationSeconds": 2000,
                                "gameMode": "ALL_PICK_RANKED",
                                "startDateTime": now_ts - 2000,
                                "parsedDateTime": now_ts - 100,
                            }
                        ]
                    }
                }
            },
        )

    with respx.mock:
        respx.get(f"{STEAM_API_BASE_URL}/IDOTA2Match_570/GetTopLiveGame/v1/").mock(
            return_value=httpx.Response(
                200,
                json={
                    "game_list": [
                        {
                            "match_id": "9096050",
                            "lobby_type": 7,
                            "players": [
                                {"account_id": 111001},
                                {"account_id": STEAM_ANONYMOUS_ACCOUNT_ID},
                            ],
                        },
                        {
                            "match_id": "9096051",
                            "lobby_type": 0,  # unranked -> ignored
                            "players": [{"account_id": 999999}],
                        },
                    ]
                },
            )
        )
        respx.get(f"{STEAM_API_BASE_URL}/IDOTA2Match_570/GetLiveLeagueGames/v1/").mock(
            return_value=httpx.Response(
                200,
                json={
                    "result": {
                        "games": [
                            {
                                "match_id": 9096052,
                                "league_id": 20511,
                                "players": [
                                    {"account_id": 222002, "team": 0},
                                    {"account_id": 333003, "team": 2},  # broadcaster -> ignored
                                ],
                            }
                        ]
                    }
                },
            )
        )
        respx.post(STRATZ_GRAPHQL_URL).mock(side_effect=stratz_bfs_handler)
        respx.get(f"{STEAM_API_BASE_URL}/IDOTA2Match_570/GetMatchHistory/v1/").mock(
            return_value=httpx.Response(
                200,
                json={
                    "result": {
                        "status": 1,
                        "matches": [
                            {"match_id": 9096011, "start_time": now_ts - 6000, "lobby_type": 7},
                            {
                                "match_id": 9096012,
                                "start_time": now_ts - 600,
                                "lobby_type": 7,
                            },  # too fresh (<5400s)
                            {
                                "match_id": 9096013,
                                "start_time": now_ts - 6000,
                                "lobby_type": 0,
                            },  # unranked
                        ],
                    }
                },
            )
        )

        async with httpx.AsyncClient() as client:
            od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            steam = SteamClient(
                "steam_tok",
                build_steam_rate_limiter(rps=20, rpm=600, rpd=90000),
                http_client=client,
            )
            eng = DiscoveryEngine(
                db=db,
                stratz=stratz,
                opendota=od,
                steam=steam,
                wall_clock=lambda: float(now_ts),
            )

            live_enqueued = await eng.discover_steam_live_seeds()
            assert live_enqueued == 2
            queued_players = sorted(
                r[0]
                for r in db._conn.execute("SELECT steam_account_id FROM players_queue").fetchall()
            )
            assert queued_players == [111001, 222002]

            bfs_enqueued = await eng.discover_bfs_from_players(
                191, active_gv_as_of=patch_as_of, stratz_gv_ids=(190, 191)
            )
            assert bfs_enqueued == 1
            assert bfs_payloads[0]["variables"] == {"gvs": [190, 191], "since": patch_as_of}
            assert "$gvs: [Int]" in str(bfs_payloads[0]["query"])

            hist_enqueued = await eng.discover_steam_player_history(
                patch_as_of, player_ids=[111001]
            )
            assert hist_enqueued == 1

    # Live league match 9096052 was enqueued with priority=10 and a 55m delay so it isn't
    # fetched while still in progress; immediately eligible matches pop first.
    popped_now = db.pop_pending_matches()
    assert sorted(m[0] for m in popped_now) == [9096010, 9096011]

    # Once its delay expires, live league match 9096052 pops first (priority=10)
    db._conn.execute("UPDATE match_queue SET available_at = 0 WHERE match_id = 9096052")
    db._conn.commit()
    popped = db.pop_pending_matches()
    assert popped[0][:2] == (9096052, "steam_live_league")
    assert sorted(m[0] for m in popped) == [9096010, 9096011, 9096052]
    db.close()


async def test_bfs_demotes_private_empty_players_and_opendota_live_explorer_work(
    tmp_path: Path,
) -> None:
    db = CollectorDB(tmp_path / "opt_sources.sqlite3")
    now_ts = 1796500000
    patch_as_of = now_ts - 86400

    # Player 7001 has private profile (returns 0 STRATZ matches); 7002 is public active
    db.enqueue_players([7001, 7002], source="match_bfs", priority=10)

    with respx.mock:
        respx.post(STRATZ_GRAPHQL_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": {
                        "p0": {"matches": []},
                        "p1": {
                            "matches": [
                                {
                                    "id": 9120001,
                                    "startDateTime": now_ts - 7200,
                                    "parsedDateTime": now_ts - 3600,
                                    "durationSeconds": 2100,
                                    "gameMode": "ALL_PICK_RANKED",
                                }
                            ]
                        },
                    }
                },
            )
        )
        respx.get(f"{OPENDOTA_API_URL}/live").mock(
            return_value=httpx.Response(
                200,
                json=[
                    # Pro league live game -> delayed opendota_live_league (priority=10)
                    {
                        "match_id": "9125001",
                        "lobby_type": 1,
                        "league_id": 20635,
                        "players": [{"account_id": 8001}],
                    },
                    # Top Watch-tab ranked live game -> delayed opendota_live_ranked
                    {
                        "match_id": "9125002",
                        "lobby_type": 7,
                        "league_id": 0,
                        "players": [{"account_id": 8002}],
                    },
                    # Event/custom lobby_type=12 -> MUST be ignored!
                    {
                        "match_id": "9125003",
                        "lobby_type": 12,
                        "league_id": 0,
                        "players": [{"account_id": 8003}],
                    },
                ],
            )
        )
        respx.get(f"{OPENDOTA_API_URL}/explorer").mock(
            return_value=httpx.Response(
                200,
                json={
                    "rows": [
                        # Finished > 30m ago -> enqueued immediately
                        {
                            "match_id": 9124001,
                            "start_time": now_ts - 6000,
                            "duration": 2200,
                            "leagueid": 20635,
                        },
                        # Just finished (< 30m ago) -> skipped for now
                        {
                            "match_id": 9124002,
                            "start_time": now_ts - 2600,
                            "duration": 2200,
                            "leagueid": 20635,
                        },
                    ]
                },
            )
        )

        async with httpx.AsyncClient() as client:
            od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            eng = DiscoveryEngine(
                db=db, stratz=stratz, opendota=od, wall_clock=lambda: float(now_ts)
            )
            assert await eng.discover_bfs_from_players(192, active_gv_as_of=patch_as_of) == 1
            assert await eng.discover_opendota_live_seeds() == 2
            assert await eng.discover_opendota_explorer_pro_matches(patch_as_of) == 1

    # Private player 7001 was demoted to priority=0 and cannot be re-promoted by enqueue_players
    row_7001 = db._conn.execute(
        "SELECT priority, last_match_id FROM players_queue WHERE steam_account_id = 7001"
    ).fetchone()
    assert row_7001["priority"] == 0
    assert row_7001["last_match_id"] is None
    db.enqueue_players([7001], source="steam_live", priority=15)
    assert (
        db._conn.execute(
            "SELECT priority FROM players_queue WHERE steam_account_id = 7001"
        ).fetchone()["priority"]
        == 0
    )

    # Active player 7002 kept priority=10 and watermark
    row_7002 = db._conn.execute(
        "SELECT priority, last_match_id FROM players_queue WHERE steam_account_id = 7002"
    ).fetchone()
    assert row_7002["priority"] == 10
    assert row_7002["last_match_id"] == 9120001

    # OpenDota /live ignored lobby_type=12 (match 9125003 & player 8003) and delayed 9125001/9125002
    all_mids = {
        r["match_id"]: (r["source"], r["priority"], r["available_at"])
        for r in db._conn.execute(
            "SELECT match_id, source, priority, available_at FROM match_queue"
        ).fetchall()
    }
    assert 9125003 not in all_mids
    assert all_mids[9125001][0] == "opendota_live_league"
    assert all_mids[9125001][1] == 10
    assert all_mids[9125001][2] > 0
    assert all_mids[9125002][0] == "opendota_live_ranked"
    assert all_mids[9125002][2] > 0
    assert all_mids[9124001] == ("opendota_explorer_pro", 10, 0)
    assert 9124002 not in all_mids
    # Explorer pro match pops first immediately, delayed live games stay held back
    popped = db.pop_pending_matches()
    assert [m[0] for m in popped] == [9124001, 9120001]
    db.close()


async def test_discovery_propagates_quota_and_auth_errors(tmp_path: Path) -> None:
    db = CollectorDB(tmp_path / "disc_errors.sqlite3")
    now_ts = 1796500000
    patch_as_of = now_ts - 86400
    db.enqueue_players([9901], source="match_bfs", priority=10)

    # Steam history propagates QuotaExhaustedError
    async with httpx.AsyncClient() as client:
        od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
        steam = SteamClient("steam_tok", build_steam_rate_limiter(), http_client=client)
        eng = DiscoveryEngine(db=db, opendota=od, steam=steam, wall_clock=lambda: float(now_ts))

        async def _raise_steam_quota(**_kw: object) -> list[dict]:
            raise QuotaExhaustedError("steam", "day", 3600.0)

        steam.get_match_history = _raise_steam_quota  # type: ignore[method-assign]
        with pytest.raises(QuotaExhaustedError):
            await eng.discover_steam_player_history(patch_as_of)

    # OpenDota pro backfill flushes forward candidates before propagating QuotaExhaustedError
    db.set_meta("opendota_pro_newest_id", "900100")
    db.set_meta("opendota_pro_backfill_cursor", "900100")

    async with httpx.AsyncClient() as client:
        od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
        eng = DiscoveryEngine(
            db=db,
            opendota=od,
            pro_min_delay_seconds=1800,
            wall_clock=lambda: float(now_ts),
        )
        call_count = {"n": 0}

        async def _pro_then_quota(*, less_than_match_id: int | None = None) -> list[dict]:
            call_count["n"] += 1
            if call_count["n"] == 1:
                return [
                    {
                        "match_id": 900150,
                        "start_time": now_ts - 6000,
                        "duration": 1800,
                        "leagueid": 1,
                    },
                    {
                        "match_id": 900100,
                        "start_time": now_ts - 7000,
                        "duration": 1800,
                        "leagueid": 1,
                    },
                ]
            raise QuotaExhaustedError("opendota", "day", 1200.0)

        od.get_pro_matches = _pro_then_quota  # type: ignore[method-assign]
        with pytest.raises(QuotaExhaustedError):
            await eng.discover_pro_matches(patch_as_of, max_pages=1)

    assert [m[0] for m in db.pop_pending_matches()] == [900150, 900100]

    # Auth errors (401/403) propagate from OpenDota public discovery and Steam live discovery
    with respx.mock:
        respx.get(f"{OPENDOTA_API_URL}/publicMatches").mock(
            return_value=httpx.Response(401, text="Unauthorized")
        )
        respx.get(f"{STEAM_API_BASE_URL}/IDOTA2Match_570/GetTopLiveGame/v1/").mock(
            return_value=httpx.Response(403, text="Forbidden")
        )
        async with httpx.AsyncClient() as client:
            od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
            steam = SteamClient("steam_tok", build_steam_rate_limiter(), http_client=client)
            eng = DiscoveryEngine(db=db, opendota=od, steam=steam, wall_clock=lambda: float(now_ts))
            with pytest.raises(httpx.HTTPStatusError):
                await eng.discover_public_seeds(patch_as_of)
            from collector.clients.steam import SteamAPIError

            with pytest.raises(SteamAPIError, match="HTTP 403"):
                await eng.discover_steam_live_seeds()

    db.close()


async def test_discovery_cursor_reset_pro_catchup_and_sequential_steam_history_flush(
    tmp_path: Path,
) -> None:
    from collector.clients.steam import SteamTransientError

    db = CollectorDB(tmp_path / "disc_reg.sqlite3")
    now_ts = 1796600000
    patch_as_of = now_ts - 86400

    # 1. Empty offset page in discover_public_seeds persists reset cursor to SQLite
    db.set_meta("opendota_public_cursor", "100")

    def _public_empty_offset(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("less_than_match_id") is None:
            return httpx.Response(
                200,
                json=[
                    {"match_id": 900000, "start_time": now_ts, "duration": 2000, "lobby_type": 7}
                ],
            )
        return httpx.Response(200, json=[])

    # 2. discover_pro_matches catches up across 4 pages (> max_pages=2, <= 6) to reach watermark
    db.set_meta("opendota_pro_newest_id", "900100")
    db.set_meta("opendota_pro_backfill_done", "1")
    pro_pages = {
        None: [{"match_id": 900400, "start_time": now_ts - 5000, "duration": 1800, "leagueid": 1}],
        "900400": [
            {"match_id": 900300, "start_time": now_ts - 5200, "duration": 1800, "leagueid": 1}
        ],
        "900300": [
            {"match_id": 900200, "start_time": now_ts - 5400, "duration": 1800, "leagueid": 1}
        ],
        "900200": [
            {"match_id": 900100, "start_time": now_ts - 5600, "duration": 1800, "leagueid": 1}
        ],
    }

    with respx.mock(assert_all_called=False) as router:
        router.get(f"{OPENDOTA_API_URL}/publicMatches").mock(side_effect=_public_empty_offset)
        router.get(f"{OPENDOTA_API_URL}/proMatches").mock(
            side_effect=lambda req: httpx.Response(
                200, json=pro_pages.get(req.url.params.get("less_than_match_id"), [])
            )
        )
        router.get(f"{STEAM_API_BASE_URL}/IDOTA2Match_570/GetTopLiveGame/v1/").mock(
            return_value=httpx.Response(503, text="down")
        )
        router.get(f"{STEAM_API_BASE_URL}/IDOTA2Match_570/GetLiveLeagueGames/v1/").mock(
            return_value=httpx.Response(503, text="down")
        )

        import collector.clients.steam as steam_mod

        orig_wait = steam_mod.wait_exponential_jitter
        steam_mod.wait_exponential_jitter = lambda **kwargs: orig_wait(multiplier=0.001, max=0.001)
        try:
            async with httpx.AsyncClient() as client:
                od = OpenDotaClient(build_opendota_rate_limiter(), http_client=client)
                steam = SteamClient("steam_tok", build_steam_rate_limiter(), http_client=client)
                eng = DiscoveryEngine(
                    db=db,
                    opendota=od,
                    steam=steam,
                    pro_min_delay_seconds=1800,
                    wall_clock=lambda: float(now_ts),
                )
                assert await eng.discover_public_seeds(patch_as_of) == 0
                assert db.get_meta("opendota_public_cursor") == str(900000 - 220_000)

                enqueued_pro = await eng.discover_pro_matches(patch_as_of, max_pages=2)
                assert enqueued_pro == 4
                assert db.get_meta("opendota_pro_newest_id") == "900400"

                with pytest.raises(SteamTransientError):
                    await eng.discover_steam_live_seeds()

                # 3. Sequential discover_steam_player_history flushes player 1 before quota error on player 2
                db.enqueue_players([30001, 30002], source="match_bfs", priority=10)
                hist_calls: list[int] = []

                async def _hist_seq(*, account_id: int, matches_requested: int = 25) -> list[dict]:
                    hist_calls.append(account_id)
                    if len(hist_calls) == 1:
                        return [{"match_id": 9200001, "start_time": now_ts - 6000, "lobby_type": 7}]
                    raise QuotaExhaustedError("steam", "day", 3600.0)

                steam.get_match_history = _hist_seq  # type: ignore[method-assign]
                with pytest.raises(QuotaExhaustedError):
                    await eng.discover_steam_player_history(patch_as_of)
        finally:
            steam_mod.wait_exponential_jitter = orig_wait

    assert hist_calls == [30001, 30002]
    assert 9200001 in {m[0] for m in db.pop_pending_matches(limit=20)}
    p1_row = db._conn.execute(
        "SELECT last_fetched_at, last_match_id FROM players_queue WHERE steam_account_id = 30001"
    ).fetchone()
    p2_row = db._conn.execute(
        "SELECT last_fetched_at FROM players_queue WHERE steam_account_id = 30002"
    ).fetchone()
    assert p1_row["last_fetched_at"] is not None and p1_row["last_match_id"] == 9200001
    assert p2_row["last_fetched_at"] is None
    db.close()
