"""Unit tests for automatic patch detection, buffer flushing, vocab rebuild, and queue reset."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pyarrow.parquet as pq
import respx

from collector.clients.stratz import StratzClient
from collector.db import CollectorDB
from collector.patch_manager import PatchManager
from collector.rate_limit import build_stratz_rate_limiter
from collector.validator import validate_and_transform_match
from shared.constants import DOTACONSTANTS_BASE_URL, STRATZ_GRAPHQL_URL
from shared.dotaconstants import DOTACONSTANTS_FILES
from tests.conftest import (
    InMemoryHFStorage,
    make_dotaconstants_payload,
    make_raw_stratz_match,
    make_stratz_constants_payload,
)


def _mock_dotaconstants(odota_payload: dict, router: respx.MockRouter | None = None) -> None:
    target = router if router is not None else respx
    for fname in DOTACONSTANTS_FILES:
        key = fname.removesuffix(".json")
        target.get(f"{DOTACONSTANTS_BASE_URL}/{fname}").mock(
            return_value=httpx.Response(200, json=odota_payload[key])
        )


async def test_patch_auto_switch_flushes_old_buffer_rebuilds_vocab_and_resets_queues(
    tmp_path: Path, sample_vocab
) -> None:
    db = CollectorDB(tmp_path / "patch.sqlite3")
    hf = InMemoryHFStorage()
    odota_payload = make_dotaconstants_payload()

    # Seed state on patch 190 (7.41f) with 2 buffered matches, pending queue, and player cursor
    db.set_active_patch(190, "7.41f", 1789430400)
    for mid in (1001, 1002):
        res = validate_and_transform_match(
            make_raw_stratz_match(match_id=mid, gv_id=190),
            active_gv_id=190,
            active_gv_name="7.41f",
            source="bfs",
            vocab=sample_vocab,
        )
        assert res.valid and res.record is not None
        db.enqueue_matches([(mid, "bfs")])
        db.mark_match_collected(mid, 190, res.record)
    db.enqueue_matches([(1003, "bfs")])  # pending on old patch
    db.enqueue_players([77777], source="match_bfs", priority=10)
    db.mark_player_fetched(77777, 1002)
    db.set_meta("opendota_public_cursor", "9000")

    # Seed existing latest.json on HF for patch 190
    await hf.upload_vocab(190, "7.41f", sample_vocab)
    await hf.update_manifest_for_patch(190, "7.41f", 1789430400, "data/gv_190_7.41f/vocab.json")

    # Now STRATZ announces new patch 191 (7.42)
    new_consts = make_stratz_constants_payload(gv_id=191, gv_name="7.42", as_of=1795000000)

    def stratz_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "GetGameVersions" in body["query"]:
            return httpx.Response(
                200, json={"data": {"constants": {"gameVersions": new_consts["gameVersions"]}}}
            )
        if "GetConstants" in body["query"]:
            return httpx.Response(200, json={"data": {"constants": new_consts}})
        raise AssertionError(f"Unexpected query: {body['query']}")

    with respx.mock:
        respx.post(STRATZ_GRAPHQL_URL).mock(side_effect=stratz_handler)
        _mock_dotaconstants(odota_payload)
        async with httpx.AsyncClient() as client:
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            pm = PatchManager(
                target_game_version="auto",
                db=db,
                stratz=stratz,
                hf_storage=hf,  # type: ignore[arg-type]
                http_client=client,
                constants_cache_dir=tmp_path / "constants",
                parquet_dir=tmp_path / "shards",
                use_valve_datafeed=False,
            )
            ctx = await pm.sync_patch()

    assert ctx.switched is True
    assert ctx.gv_id == 191
    assert ctx.gv_name == "7.42"
    assert ctx.as_of_datetime == 1795000000

    # 1. Old patch buffer was flushed to data/gv_190_7.41f/*.parquet and cleared locally
    old_shards = [
        k for k in hf.files if k.startswith("data/gv_190_7.41f/") and k.endswith(".parquet")
    ]
    assert len(old_shards) == 1
    assert db.count_buffered_matches(190) == 0
    assert list((tmp_path / "shards").glob("*.parquet")) == []

    # Verify old shard readable via PyArrow with 2 rows
    tmp_parquet = tmp_path / "verify_old.parquet"
    tmp_parquet.write_bytes(hf.files[old_shards[0]])
    assert pq.read_table(tmp_parquet).num_rows == 2

    # 2. New vocab.json uploaded & latest.json points to patch 191
    assert "data/gv_191_7.42/vocab.json" in hf.files
    latest = json.loads(hf.files["latest.json"].decode("utf-8"))
    assert latest["game_version_id"] == 191
    assert latest["game_version_name"] == "7.42"
    assert latest["vocab_path"] == "data/gv_191_7.42/vocab.json"
    assert latest["shards"] == []

    # 3. match_queue cleared, players_queue cursors reset (player kept!)
    assert db.pop_pending_matches() == []
    assert db.get_meta("opendota_public_cursor") is None
    players = db.pop_players_for_bfs(limit=10, cooldown_seconds=1800)
    assert players == [(77777, None)]
    db.close()


async def test_manual_target_game_version_pinning(tmp_path: Path) -> None:
    db = CollectorDB(tmp_path / "pin.sqlite3")
    hf = InMemoryHFStorage()
    consts = make_stratz_constants_payload(gv_id=190, gv_name="7.41f", as_of=1789430400)
    consts["gameVersions"].append({"id": 191, "name": "7.42", "asOfDateTime": 1795000000})

    def stratz_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "GetGameVersions" in body["query"]:
            return httpx.Response(
                200, json={"data": {"constants": {"gameVersions": consts["gameVersions"]}}}
            )
        return httpx.Response(200, json={"data": {"constants": consts}})

    with respx.mock:
        respx.post(STRATZ_GRAPHQL_URL).mock(side_effect=stratz_handler)
        _mock_dotaconstants(make_dotaconstants_payload())
        async with httpx.AsyncClient() as client:
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            pm = PatchManager(
                target_game_version="190",
                db=db,
                stratz=stratz,
                hf_storage=hf,  # type: ignore[arg-type]
                http_client=client,
                constants_cache_dir=tmp_path / "constants",
                parquet_dir=tmp_path / "shards",
                use_valve_datafeed=False,
            )
            ctx = await pm.sync_patch()

    assert ctx.gv_id == 190
    assert ctx.gv_name == "7.41f"
    db.close()


def test_hf_storage_manifest_uses_v2_schema_and_ignores_v1_shards() -> None:
    from collector.clients.hf_storage import HFDatasetStorage
    from shared.constants import PARQUET_SCHEMA_VERSION, VOCAB_SCHEMA_VERSION

    old_manifest = {
        "schema_version": 1,
        "game_version_id": 190,
        "shards": [{"path": "data/gv_190_7.41f/old.parquet", "num_rows": 100}],
    }
    assert HFDatasetStorage._compatible_existing_shards(old_manifest, 190) == []

    v2_manifest = HFDatasetStorage._build_manifest(
        gv_id=190,
        gv_name="7.41f",
        as_of_datetime=1789430400,
        vocab_path="data/gv_190_7.41f/vocab.json",
        shards=[{"path": "data/gv_190_7.41f/new.parquet", "num_rows": 50}],
    )
    assert v2_manifest["schema_version"] == PARQUET_SCHEMA_VERSION == 2
    assert v2_manifest["parquet_schema_version"] == 2
    assert v2_manifest["vocab_schema_version"] == VOCAB_SCHEMA_VERSION
    assert HFDatasetStorage._compatible_existing_shards(v2_manifest, 190) == v2_manifest["shards"]


async def test_sync_patch_upgrades_stale_v1_hf_manifest_even_when_patch_unchanged(
    tmp_path: Path, sample_vocab
) -> None:
    from shared.constants import PARQUET_SCHEMA_VERSION, VOCAB_SCHEMA_VERSION

    db = CollectorDB(tmp_path / "upgrade.sqlite3")
    hf = InMemoryHFStorage()
    consts = make_stratz_constants_payload(gv_id=190, gv_name="7.41f", as_of=1789430400)
    odota = make_dotaconstants_payload()

    # Local SQLite and local vocab cache already say gv 190 + v2, while HF still hosts v1 manifest/shard.
    db.set_active_patch(190, "7.41f", 1789430400)
    constants_dir = tmp_path / "constants"
    constants_dir.mkdir(parents=True, exist_ok=True)
    (constants_dir / "vocab_190.json").write_text(json.dumps(sample_vocab), encoding="utf-8")

    stale_v1_manifest = {
        "schema_version": 1,
        "game_version_id": 190,
        "game_version_name": "7.41f",
        "as_of_datetime": 1789430400,
        "data_prefix": "data/gv_190_7.41f/",
        "vocab_path": "data/gv_190_7.41f/vocab.json",
        "shards": [{"path": "data/gv_190_7.41f/v1_shard.parquet", "num_rows": 500}],
        "total_matches": 500,
    }
    hf.files["latest.json"] = json.dumps(stale_v1_manifest).encode("utf-8")
    hf.files["data/gv_190_7.41f/vocab.json"] = json.dumps({"schema_version": 1}).encode("utf-8")

    def stratz_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "GetGameVersions" in body["query"]:
            return httpx.Response(
                200, json={"data": {"constants": {"gameVersions": consts["gameVersions"]}}}
            )
        if "GetConstants" in body["query"]:
            return httpx.Response(200, json={"data": {"constants": consts}})
        raise AssertionError(f"Unexpected query: {body['query']}")

    with respx.mock:
        respx.post(STRATZ_GRAPHQL_URL).mock(side_effect=stratz_handler)
        _mock_dotaconstants(odota)
        async with httpx.AsyncClient() as client:
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            pm = PatchManager(
                target_game_version="auto",
                db=db,
                stratz=stratz,
                hf_storage=hf,  # type: ignore[arg-type]
                http_client=client,
                constants_cache_dir=constants_dir,
                parquet_dir=tmp_path / "shards",
                use_valve_datafeed=False,
            )
            ctx = await pm.sync_patch()

    assert ctx.gv_id == 190
    uploaded_vocab = json.loads(hf.files["data/gv_190_7.41f/vocab.json"].decode("utf-8"))
    assert uploaded_vocab["schema_version"] == VOCAB_SCHEMA_VERSION == 2
    manifest = json.loads(hf.files["latest.json"].decode("utf-8"))
    assert manifest["schema_version"] == PARQUET_SCHEMA_VERSION == 2
    assert manifest["parquet_schema_version"] == 2
    assert manifest["vocab_schema_version"] == VOCAB_SCHEMA_VERSION
    assert manifest["shards"] == []
    assert manifest["total_matches"] == 0
    db.close()


async def test_sync_patch_rebuilds_stale_local_v1_vocab_cache(tmp_path: Path) -> None:
    from shared.constants import VOCAB_SCHEMA_VERSION

    db = CollectorDB(tmp_path / "stale_local.sqlite3")
    hf = InMemoryHFStorage()
    consts = make_stratz_constants_payload(gv_id=190, gv_name="7.41f", as_of=1789430400)
    odota = make_dotaconstants_payload()

    db.set_active_patch(190, "7.41f", 1789430400)
    constants_dir = tmp_path / "constants"
    constants_dir.mkdir(parents=True, exist_ok=True)
    (constants_dir / "vocab_190.json").write_text(
        json.dumps({"schema_version": 1, "game_version_id": 190}),
        encoding="utf-8",
    )

    def stratz_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "GetGameVersions" in body["query"]:
            return httpx.Response(
                200, json={"data": {"constants": {"gameVersions": consts["gameVersions"]}}}
            )
        if "GetConstants" in body["query"]:
            return httpx.Response(200, json={"data": {"constants": consts}})
        raise AssertionError(f"Unexpected query: {body['query']}")

    with respx.mock:
        respx.post(STRATZ_GRAPHQL_URL).mock(side_effect=stratz_handler)
        _mock_dotaconstants(odota)
        async with httpx.AsyncClient() as client:
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            pm = PatchManager(
                target_game_version="auto",
                db=db,
                stratz=stratz,
                hf_storage=hf,  # type: ignore[arg-type]
                http_client=client,
                constants_cache_dir=constants_dir,
                parquet_dir=tmp_path / "shards",
                use_valve_datafeed=False,
            )
            ctx = await pm.sync_patch()

    assert ctx.vocab["schema_version"] == VOCAB_SCHEMA_VERSION == 2
    saved_local = json.loads((constants_dir / "vocab_190.json").read_text(encoding="utf-8"))
    assert saved_local["schema_version"] == 2
    db.close()


async def test_hf_read_latest_manifest_no_retry_on_not_found_and_retries_transient(
    tmp_path: Path, sample_vocab
) -> None:
    from huggingface_hub.errors import EntryNotFoundError

    from collector.clients.hf_storage import HFDatasetStorage
    from collector.patch_manager import PatchManager

    storage = HFDatasetStorage(repo_id="rizeru/d2oracle-data", token="fake_hf")
    storage._read_latest_manifest_sync.retry.sleep = lambda _seconds: None  # type: ignore[attr-defined]

    class StubApi:
        def __init__(self, outcomes: list[object]) -> None:
            self._outcomes = list(outcomes)
            self.calls = 0

        def hf_hub_download(self, **kwargs) -> str:
            self.calls += 1
            outcome = self._outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            manifest_path = tmp_path / "latest.json"
            manifest_path.write_text(json.dumps(outcome), encoding="utf-8")
            return str(manifest_path)

    # EntryNotFoundError returns None immediately without tenacity retries
    not_found_api = StubApi([EntryNotFoundError("missing latest.json")])
    storage._api = not_found_api  # type: ignore[assignment]
    assert await storage.read_latest_manifest() is None
    assert not_found_api.calls == 1

    # Transient errors retry up to 3 attempts and succeed once HF recovers
    transient_api = StubApi(
        [
            RuntimeError("502 Bad Gateway"),
            RuntimeError("503 Service Unavailable"),
            {"schema_version": 2, "total_matches": 5000},
        ]
    )
    storage._api = transient_api  # type: ignore[assignment]
    manifest = await storage.read_latest_manifest()
    assert manifest == {"schema_version": 2, "total_matches": 5000}
    assert transient_api.calls == 3

    # flush_buffer_for_patch also cleans records / Parquet file cleanly with Arrow pool release
    db = CollectorDB(tmp_path / "flush_release.sqlite3")
    hf = InMemoryHFStorage()
    res = validate_and_transform_match(
        make_raw_stratz_match(match_id=95001, gv_id=190),
        active_gv_id=190,
        active_gv_name="7.41f",
        source="bfs",
        vocab=sample_vocab,
    )
    assert res.valid and res.record is not None
    db.enqueue_matches([(95001, "bfs")])
    db.mark_match_collected(95001, 190, res.record)
    async with httpx.AsyncClient() as client:
        pm = PatchManager(
            target_game_version="auto",
            db=db,
            stratz=StratzClient("tok", build_stratz_rate_limiter(), http_client=client),
            hf_storage=hf,  # type: ignore[arg-type]
            http_client=client,
            constants_cache_dir=tmp_path / "constants",
            parquet_dir=tmp_path / "shards",
        )
        out = await pm.flush_buffer_for_patch(
            gv_id=190, gv_name="7.41f", as_of_datetime=1789430400, is_active_patch=True
        )
    assert out is not None
    assert db.count_buffered_matches(190) == 0
    assert list((tmp_path / "shards").glob("*.parquet")) == []
    db.close()


async def test_valve_ahead_patch_switch_resets_pro_backfill_and_continues_on_stratz_catchup(
    tmp_path: Path, sample_vocab
) -> None:
    from shared.constants import DOTA2_DATAFEED_BASE_URL

    db = CollectorDB(tmp_path / "valve_ahead.sqlite3")
    hf = InMemoryHFStorage()
    odota_payload = make_dotaconstants_payload()

    db.set_active_patch(190, "7.41f", 1789430400)
    db.set_meta("opendota_pro_backfill_done", "1")
    db.set_meta("opendota_pro_backfill_cursor", "9090000")
    await hf.upload_vocab(190, "7.41f", sample_vocab)
    await hf.update_manifest_for_patch(190, "7.41f", 1789430400, "data/gv_190_7.41f/vocab.json")

    stratz_versions = [
        {"id": 190, "name": "7.41f", "asOfDateTime": 1789430400},
    ]
    consts_190 = make_stratz_constants_payload(gv_id=190, gv_name="7.41f", as_of=1789430400)

    consts_queries: list[int] = []

    def stratz_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        q = body["query"]
        if "GetGameVersions" in q:
            return httpx.Response(
                200, json={"data": {"constants": {"gameVersions": stratz_versions}}}
            )
        if "GetConstants" in q:
            gv_arg = int(body["variables"]["gv"])
            consts_queries.append(gv_arg)
            assert gv_arg in (190, 191)
            return httpx.Response(200, json={"data": {"constants": consts_190}})
        raise AssertionError(f"Unexpected query: {q}")

    def valve_handler(request: httpx.Request) -> httpx.Response:
        ep = request.url.path.rsplit("/", 1)[-1]
        if ep == "patchnoteslist":
            return httpx.Response(
                200,
                json={
                    "patches": [
                        {"patch_number": "7.41f", "patch_timestamp": 1789455600},
                        {"patch_number": "7.42", "patch_timestamp": 1794988800},
                    ]
                },
            )
        if ep == "herolist":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "data": {
                            "heroes": [
                                {"id": 155, "name": "npc_dota_hero_largo", "name_loc": "Largo"}
                            ]
                        }
                    }
                },
            )
        if ep == "herodata":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "data": {
                            "heroes": [
                                {
                                    "id": 155,
                                    "name": "npc_dota_hero_largo",
                                    "name_loc": "Largo",
                                    "primary_attr": 0,
                                    "attack_capability": 1,
                                    "abilities": [],
                                    "talents": [
                                        {
                                            "id": 8001 + i,
                                            "name": f"special_bonus_unique_largo_{i + 1}",
                                            "name_loc": f"Tal {i + 1}",
                                        }
                                        for i in range(8)
                                    ],
                                }
                            ]
                        }
                    }
                },
            )
        if ep == "itemlist":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "data": {
                            "itemabilities": [
                                {
                                    "id": 1,
                                    "name": "item_blink",
                                    "neutral_item_tier": -1,
                                    "recipes": [],
                                }
                            ]
                        }
                    }
                },
            )
        if ep == "itemdata":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "data": {
                            "items": [
                                {
                                    "id": 1,
                                    "name": "item_blink",
                                    "name_loc": "Blink Dagger",
                                    "item_cost": 2250,
                                    "item_quality": 1,
                                    "item_neutral_tier": 4294967295,
                                }
                            ]
                        }
                    }
                },
            )
        if ep == "abilitylist":
            return httpx.Response(200, json={"result": {"data": {"itemabilities": []}}})
        if ep == "patchnotes":
            return httpx.Response(200, json={"items": []})
        raise AssertionError(f"Unexpected Valve path: {ep}")

    with respx.mock(assert_all_called=False) as router:
        router.post(STRATZ_GRAPHQL_URL).mock(side_effect=stratz_handler)
        router.get(url__startswith=DOTA2_DATAFEED_BASE_URL).mock(side_effect=valve_handler)
        _mock_dotaconstants(odota_payload, router=router)
        async with httpx.AsyncClient() as client:
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            pm = PatchManager(
                target_game_version="auto",
                db=db,
                stratz=stratz,
                hf_storage=hf,  # type: ignore[arg-type]
                http_client=client,
                constants_cache_dir=tmp_path / "constants",
                parquet_dir=tmp_path / "shards",
                wall_clock=lambda: 1795043000.0,
            )
            ctx = await pm.sync_patch()

            assert ctx.switched is True
            assert ctx.gv_id == 191
            assert ctx.gv_name == "7.42"
            assert ctx.valve_ahead is True
            assert ctx.stratz_gv_ids == (190, 191)
            assert ctx.min_start_datetime == 1794988800 + 43200
            # Pro backfill flags cleared on patch switch
            assert db.get_meta("opendota_pro_backfill_done") is None
            assert db.get_meta("opendota_pro_backfill_cursor") is None

            # Enqueue a 7.42 match, then simulate STRATZ catching up and publishing gv 191
            db.enqueue_matches([(9096009999, "bfs")])
            stratz_versions.append({"id": 191, "name": "7.42", "asOfDateTime": 1795050000})
            ctx2 = await pm.sync_patch()

            assert ctx2.switched is False
            assert ctx2.gv_id == 191
            assert ctx2.valve_ahead is False
            assert ctx2.stratz_gv_ids == (191,)
            # Transitioning valveAhead: True -> False MUST refresh vocab using STRATZ's real gv=191 constants
            assert consts_queries == [190, 191]
            assert [m[0] for m in db.pop_pending_matches()] == [9096009999]

    db.close()


async def test_sync_patch_skip_hf_upload_and_pre_deploy_lookback(tmp_path: Path) -> None:
    from shared.constants import DOTA2_DATAFEED_BASE_URL

    db = CollectorDB(tmp_path / "no_upload.sqlite3")
    hf = InMemoryHFStorage()
    odota_payload = make_dotaconstants_payload()

    stratz_versions = [{"id": 190, "name": "7.41f", "asOfDateTime": 1789430400}]
    consts_190 = make_stratz_constants_payload(gv_id=190, gv_name="7.41f", as_of=1789430400)

    def stratz_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        q = body["query"]
        if "GetGameVersions" in q:
            return httpx.Response(
                200, json={"data": {"constants": {"gameVersions": stratz_versions}}}
            )
        if "GetConstants" in q:
            return httpx.Response(200, json={"data": {"constants": consts_190}})
        raise AssertionError(f"Unexpected query: {q}")

    def valve_handler(request: httpx.Request) -> httpx.Response:
        ep = request.url.path.rsplit("/", 1)[-1]
        if ep == "patchnoteslist":
            return httpx.Response(
                200,
                json={
                    "patches": [
                        {"patch_number": "7.41f", "patch_timestamp": 1789455600},
                        {"patch_number": "7.42", "patch_timestamp": 1794988800},
                    ]
                },
            )
        if ep == "herolist":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "data": {
                            "heroes": [
                                {"id": 155, "name": "npc_dota_hero_largo", "name_loc": "Largo"}
                            ]
                        }
                    }
                },
            )
        if ep == "herodata":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "data": {
                            "heroes": [
                                {
                                    "id": 155,
                                    "name": "npc_dota_hero_largo",
                                    "name_loc": "Largo",
                                    "primary_attr": 0,
                                    "attack_capability": 1,
                                    "abilities": [],
                                    "talents": [
                                        {
                                            "id": 8001 + i,
                                            "name": f"special_bonus_unique_largo_{i + 1}",
                                            "name_loc": f"Tal {i + 1}",
                                        }
                                        for i in range(8)
                                    ],
                                }
                            ]
                        }
                    }
                },
            )
        if ep == "itemlist":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "data": {
                            "itemabilities": [
                                {
                                    "id": 1,
                                    "name": "item_blink",
                                    "neutral_item_tier": -1,
                                    "recipes": [],
                                }
                            ]
                        }
                    }
                },
            )
        if ep == "itemdata":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "data": {
                            "items": [
                                {
                                    "id": 1,
                                    "name": "item_blink",
                                    "name_loc": "Blink Dagger",
                                    "item_cost": 2250,
                                    "item_quality": 1,
                                    "item_neutral_tier": 4294967295,
                                }
                            ]
                        }
                    }
                },
            )
        if ep == "abilitylist":
            return httpx.Response(200, json={"result": {"data": {"itemabilities": []}}})
        if ep == "patchnotes":
            return httpx.Response(200, json={"items": []})
        raise AssertionError(f"Unexpected Valve path: {ep}")

    # Wall clock is 10000s after patch_timestamp (< 43200s deploy floor -> 7200s lookback applies)
    now_ts = 1794988800 + 10000
    with respx.mock(assert_all_called=False) as router:
        router.post(STRATZ_GRAPHQL_URL).mock(side_effect=stratz_handler)
        router.get(url__startswith=DOTA2_DATAFEED_BASE_URL).mock(side_effect=valve_handler)
        _mock_dotaconstants(odota_payload, router=router)
        async with httpx.AsyncClient() as client:
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            pm = PatchManager(
                target_game_version="auto",
                db=db,
                stratz=stratz,
                hf_storage=hf,  # type: ignore[arg-type]
                http_client=client,
                constants_cache_dir=tmp_path / "constants",
                parquet_dir=tmp_path / "shards",
                wall_clock=lambda: float(now_ts),
            )
            ctx = await pm.sync_patch(skip_hf_upload=True)

            assert ctx.gv_id == 191
            assert ctx.gv_name == "7.42"
            assert ctx.min_start_datetime == now_ts - 7200
            assert hf.files == {}
            assert (tmp_path / "constants" / "vocab_191.json").exists()

    db.close()


async def test_valve_ahead_synthetic_gv_id_mismatch_reconciles_buffer_and_hf(
    tmp_path: Path, sample_vocab
) -> None:
    """When STRATZ publishes same patch_name under a different gv_id (e.g. 192 instead of synthetic 191)."""
    from shared.constants import DOTA2_DATAFEED_BASE_URL

    db = CollectorDB(tmp_path / "mismatch.sqlite3")
    hf = InMemoryHFStorage()
    odota = make_dotaconstants_payload()

    # Collector was running Valve-ahead on synthetic gv=191 ("7.42") with 2 buffered matches
    db.set_active_patch(191, "7.42", 1794988800, min_start_datetime=1795032000, valve_ahead=True)
    for mid in (9901, 9902):
        res = validate_and_transform_match(
            make_raw_stratz_match(match_id=mid, gv_id=190),
            active_gv_id=191,
            active_gv_name="7.42",
            source="bfs",
            vocab=sample_vocab,
            allowed_gv_ids=(190, 191),
        )
        assert res.valid and res.record is not None
        db.enqueue_matches([(mid, "bfs")])
        db.mark_match_collected(mid, 191, res.record)
    db.enqueue_matches(
        [(9903, "bfs")]
    )  # pending match must NOT be wiped on same-patch reconciliation

    # STRATZ publishes "7.42" as gv_id=192 (skipping 191)
    consts_192 = make_stratz_constants_payload(gv_id=192, gv_name="7.42", as_of=1795050000)

    def stratz_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        q = body["query"]
        if "GetGameVersions" in q:
            return httpx.Response(
                200, json={"data": {"constants": {"gameVersions": consts_192["gameVersions"]}}}
            )
        if "GetConstants" in q:
            assert int(body["variables"]["gv"]) == 192
            return httpx.Response(200, json={"data": {"constants": consts_192}})
        raise AssertionError(f"Unexpected query: {q}")

    with respx.mock(assert_all_called=False) as router:
        router.post(STRATZ_GRAPHQL_URL).mock(side_effect=stratz_handler)
        router.get(url__startswith=DOTA2_DATAFEED_BASE_URL).mock(
            return_value=httpx.Response(
                200,
                json={"patches": [{"patch_number": "7.42", "patch_timestamp": 1794988800}]},
            )
        )
        for fname in DOTACONSTANTS_FILES:
            router.get(f"{DOTACONSTANTS_BASE_URL}/{fname}").mock(
                return_value=httpx.Response(200, json=odota[fname.removesuffix(".json")])
            )
        async with httpx.AsyncClient() as client:
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            pm = PatchManager(
                target_game_version="auto",
                db=db,
                stratz=stratz,
                hf_storage=hf,  # type: ignore[arg-type]
                http_client=client,
                constants_cache_dir=tmp_path / "constants",
                parquet_dir=tmp_path / "shards",
                use_valve_datafeed=False,
            )
            ctx = await pm.sync_patch()

    assert ctx.switched is False
    assert ctx.gv_id == 192
    assert ctx.gv_name == "7.42"
    assert ctx.valve_ahead is False
    # Buffered matches were migrated cleanly from 191 -> 192 and pending queue preserved
    assert db.count_buffered_matches(191) == 0
    assert db.count_buffered_matches(192) == 2
    migrated_rows = db.fetch_buffered_matches(192)
    assert all(r["game_version_id"] == 192 for r in migrated_rows)
    assert [m[0] for m in db.pop_pending_matches()] == [9903]
    latest = json.loads(hf.files["latest.json"].decode("utf-8"))
    assert latest["game_version_id"] == 192
    assert latest["vocab_path"] == "data/gv_192_7.42/vocab.json"
    db.close()


async def test_bounded_patch_switch_flush_and_chunked_parquet_and_atomic_hf_commit(
    tmp_path: Path, sample_vocab
) -> None:
    import pytest
    from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError

    from collector.clients.hf_storage import HFDatasetStorage
    from collector.parquet_writer import write_parquet_shard

    # 1. Chunked Parquet write with small chunk_size produces identical readable table
    records = []
    for mid in range(1, 8):
        res = validate_and_transform_match(
            make_raw_stratz_match(match_id=mid, gv_id=190),
            active_gv_id=190,
            active_gv_name="7.41f",
            source="bfs",
            vocab=sample_vocab,
        )
        assert res.valid and res.record is not None
        records.append(res.record)

    shard_path, meta = write_parquet_shard(iter(records), tmp_path / "chunked", chunk_size=3)
    assert shard_path.name == "matches_1_7_7.parquet"
    assert meta["num_rows"] == 7
    assert pq.read_table(shard_path).num_rows == 7

    # 2. Patch switch flushes old patch in bounded flush_batch_size shards (7 rows with batch=3 -> 3 shards)
    db = CollectorDB(tmp_path / "bounded_switch.sqlite3")
    hf = InMemoryHFStorage()
    db.set_active_patch(190, "7.41f", 1789430400)
    for rec in records:
        db.enqueue_matches([(rec["match_id"], "bfs")])
        db.mark_match_collected(rec["match_id"], 190, rec)

    new_consts = make_stratz_constants_payload(gv_id=191, gv_name="7.42", as_of=1795000000)

    def stratz_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "GetGameVersions" in body["query"]:
            return httpx.Response(
                200, json={"data": {"constants": {"gameVersions": new_consts["gameVersions"]}}}
            )
        return httpx.Response(200, json={"data": {"constants": new_consts}})

    with respx.mock:
        respx.post(STRATZ_GRAPHQL_URL).mock(side_effect=stratz_handler)
        _mock_dotaconstants(make_dotaconstants_payload())
        async with httpx.AsyncClient() as client:
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            pm = PatchManager(
                target_game_version="auto",
                db=db,
                stratz=stratz,
                hf_storage=hf,  # type: ignore[arg-type]
                http_client=client,
                constants_cache_dir=tmp_path / "constants",
                parquet_dir=tmp_path / "shards",
                use_valve_datafeed=False,
                flush_batch_size=3,
            )
            await pm.sync_patch()

    old_shards = [
        k for k in hf.files if k.startswith("data/gv_190_7.41f/") and k.endswith(".parquet")
    ]
    assert len(old_shards) == 3  # 3 + 3 + 1 bounded shards
    assert db.count_buffered_matches(190) == 0
    db.close()

    # 3. HFDatasetStorage uses atomic single-commit create_commit and does NOT retry HTTP 401/403
    storage = HFDatasetStorage(repo_id="rizeru/d2oracle-data", token="fake_hf")
    storage._create_commit_sync.retry.sleep = lambda _s: None  # type: ignore[attr-defined]
    storage._read_latest_manifest_sync.retry.sleep = lambda _s: None  # type: ignore[attr-defined]

    class AtomicStubApi:
        def __init__(self, fail_auth: bool = False) -> None:
            self.fail_auth = fail_auth
            self.commits: list[tuple[list, str]] = []
            self.commit_calls = 0

        def hf_hub_download(self, **kwargs) -> str:
            raise EntryNotFoundError("no manifest yet")

        def create_commit(self, *, repo_id, repo_type, operations, commit_message):
            self.commit_calls += 1
            if self.fail_auth:
                resp = httpx.Response(401, request=httpx.Request("POST", "https://huggingface.co"))
                raise HfHubHTTPError("401 Client Error: Unauthorized", response=resp)
            self.commits.append((operations, commit_message))
            return "ok"

    ok_api = AtomicStubApi(fail_auth=False)
    storage._api = ok_api  # type: ignore[assignment]
    manifest = await storage.upload_shard_and_update_manifest(
        gv_id=190,
        gv_name="7.41f",
        as_of_datetime=1789430400,
        shard_path=shard_path,
        shard_meta=meta,
        is_active_patch=True,
    )
    assert manifest is not None
    assert ok_api.commit_calls == 1
    assert [op.path_in_repo for op in ok_api.commits[0][0]] == [
        "data/gv_190_7.41f/matches_1_7_7.parquet",
        "latest.json",
    ]

    auth_api = AtomicStubApi(fail_auth=True)
    storage._api = auth_api  # type: ignore[assignment]
    with pytest.raises(HfHubHTTPError):
        await storage.upload_shard_and_update_manifest(
            gv_id=190,
            gv_name="7.41f",
            as_of_datetime=1789430400,
            shard_path=shard_path,
            shard_meta=meta,
            is_active_patch=True,
        )
    assert auth_api.commit_calls == 1  # Zero retries on HTTP 401!


async def test_hf_storage_normalizes_wrapped_lfs_errors_and_invalid_manifest(
    tmp_path: Path,
) -> None:
    """Wrapped LFS RuntimeError(cause=HfHubHTTPError) and corrupt remote latest.json stay classified."""
    import pytest
    from huggingface_hub.errors import HfHubHTTPError

    from collector.clients.hf_storage import HFDatasetStorage, HFStorageError, is_hf_auth_error

    storage = HFDatasetStorage(repo_id="rizeru/d2oracle-data", token="fake_hf")
    storage._create_commit_sync.retry.sleep = lambda _s: None  # type: ignore[attr-defined]
    storage._read_latest_manifest_sync.retry.sleep = lambda _s: None  # type: ignore[attr-defined]

    class WrappedLfsApi:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code
            self.calls = 0

        def create_commit(self, **_kwargs):
            self.calls += 1
            resp = httpx.Response(
                self.status_code, request=httpx.Request("PUT", "https://huggingface.co/lfs")
            )
            cause = HfHubHTTPError(f"HTTP {self.status_code}", response=resp)
            raise RuntimeError("Error while uploading LFS file") from cause

    # 1. Transient 503 wrapped in RuntimeError unwraps to HfHubHTTPError after retries
    lfs_503 = WrappedLfsApi(503)
    storage._api = lfs_503  # type: ignore[assignment]
    with pytest.raises(HfHubHTTPError):
        storage._create_commit_sync([], "msg")
    assert lfs_503.calls == 3

    # 2. Auth 401 wrapped in RuntimeError unwraps and fails fast (1 call, detected by is_hf_auth_error)
    lfs_401 = WrappedLfsApi(401)
    storage._api = lfs_401  # type: ignore[assignment]
    with pytest.raises(HfHubHTTPError) as exc_info:
        storage._create_commit_sync([], "msg")
    assert lfs_401.calls == 1
    assert is_hf_auth_error(exc_info.value)

    # 3. Corrupt remote latest.json raises HFStorageError without retrying
    class CorruptManifestApi:
        def __init__(self) -> None:
            self.calls = 0

        def hf_hub_download(self, *, local_dir: str, filename: str, **_kwargs) -> str:
            self.calls += 1
            p = Path(local_dir) / filename
            p.write_text("{not valid json", encoding="utf-8")
            return str(p)

    corrupt_api = CorruptManifestApi()
    storage._api = corrupt_api  # type: ignore[assignment]
    with pytest.raises(HFStorageError, match="Invalid JSON"):
        await storage.read_latest_manifest()
    assert corrupt_api.calls == 1


async def test_atomic_patch_switch_preserves_players_on_hf_failure(
    tmp_path: Path, sample_vocab
) -> None:
    import pytest
    from huggingface_hub.errors import HfHubHTTPError

    db = CollectorDB(tmp_path / "atomic_switch.sqlite3")
    db.set_active_patch(190, "7.41f", 1789430400)
    db.enqueue_matches([(1003, "bfs")])
    db.enqueue_players([77777], source="match_bfs", priority=10)

    class FailOnceVocabHF(InMemoryHFStorage):
        def __init__(self) -> None:
            super().__init__()
            self.vocab_calls = 0

        async def upload_vocab(self, gv_id: int, gv_name: str, vocab: dict) -> str:
            self.vocab_calls += 1
            if self.vocab_calls == 1:
                resp = httpx.Response(503, request=httpx.Request("POST", "https://huggingface.co"))
                raise HfHubHTTPError("HF 503", response=resp)
            return await super().upload_vocab(gv_id, gv_name, vocab)

    hf = FailOnceVocabHF()
    new_consts = make_stratz_constants_payload(gv_id=191, gv_name="7.42", as_of=1795000000)

    def stratz_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "GetGameVersions" in body["query"]:
            return httpx.Response(
                200, json={"data": {"constants": {"gameVersions": new_consts["gameVersions"]}}}
            )
        return httpx.Response(200, json={"data": {"constants": new_consts}})

    with respx.mock:
        respx.post(STRATZ_GRAPHQL_URL).mock(side_effect=stratz_handler)
        _mock_dotaconstants(make_dotaconstants_payload())
        async with httpx.AsyncClient() as client:
            stratz = StratzClient("tok", build_stratz_rate_limiter(), http_client=client)
            pm = PatchManager(
                target_game_version="auto",
                db=db,
                stratz=stratz,
                hf_storage=hf,  # type: ignore[arg-type]
                http_client=client,
                constants_cache_dir=tmp_path / "constants",
                parquet_dir=tmp_path / "shards",
                use_valve_datafeed=False,
            )

            # First attempt fails on HF upload -> local DB must remain untouched (no premature reset)
            with pytest.raises(HfHubHTTPError):
                await pm.sync_patch()
            assert db.get_active_patch()["id"] == 190
            assert [m[0] for m in db.pop_pending_matches()] == [1003]
            p_before = db._conn.execute(
                "SELECT priority FROM players_queue WHERE steam_account_id = 77777"
            ).fetchone()
            assert p_before is not None and p_before["priority"] == 10

            # Second attempt succeeds -> switches atomically and preserves demoted player 77777
            ctx = await pm.sync_patch()
            assert ctx.switched is True and ctx.gv_id == 191
            assert db.get_active_patch()["id"] == 191
            assert db.pop_pending_matches() == []
            p_after = db._conn.execute(
                "SELECT priority FROM players_queue WHERE steam_account_id = 77777"
            ).fetchone()
            assert p_after is not None and p_after["priority"] == 1

    db.close()


async def test_manual_target_game_version_pinning_and_itemlist_drift(
    tmp_path: Path, monkeypatch
) -> None:
    db = CollectorDB(tmp_path / "pin_bugs.sqlite3")
    hf = InMemoryHFStorage()
    valve_patches = [
        {"patch_number": "7.41f", "patch_timestamp": 1789455600},
        {"patch_number": "7.42", "patch_timestamp": 1795200000},
    ]

    async with httpx.AsyncClient() as client:
        # 1. _resolve_target_patch pinned to latest patch must NOT set max_start to its own timestamp
        pm_stratz = PatchManager(
            target_game_version="191",
            db=db,
            stratz=StratzClient("tok", build_stratz_rate_limiter(), http_client=client),
            hf_storage=hf,  # type: ignore[arg-type]
            http_client=client,
            constants_cache_dir=tmp_path / "c1",
            parquet_dir=tmp_path / "s1",
        )
        stratz_versions = [
            {"id": 190, "name": "7.41f", "asOfDateTime": 1789430400},
            # Valve timestamp is > 86400s after stratz asOfDateTime
            {"id": 191, "name": "7.42", "asOfDateTime": 1795000000},
        ]
        target, _cid, _gvs, _min_st, max_st, valve_ahead = pm_stratz._resolve_target_patch(
            stratz_versions, valve_patches, None
        )
        assert target["id"] == 191
        assert max_st is None
        assert valve_ahead is False

        # 2. _resolve_valve_only_patch pinned to older patch uses that patch's timestamp, not latest_ts
        pm_valve = PatchManager(
            target_game_version="190",
            db=db,
            stratz=None,
            hf_storage=hf,  # type: ignore[arg-type]
            http_client=client,
            constants_cache_dir=tmp_path / "c2",
            parquet_dir=tmp_path / "s2",
        )
        prev_active = {"id": 190, "name": "7.41f", "asOfDateTime": 1789455600}
        v_target, _vcid, _vgvs, _vmin, vmax, _va = pm_valve._resolve_valve_only_patch(
            valve_patches, prev_active, None
        )
        assert v_target == {"id": 190, "name": "7.41f", "asOfDateTime": 1789455600}
        assert vmax == 1795200000

        # 3. Mid-patch itemlist drift triggers vocab rebuild on new non-neutral/non-recipe item
        items_state = [
            {"id": 1, "name": "item_blink", "neutral_item_tier": -1, "recipes": []},
            {"id": 9001, "name": "item_recipe_blink", "neutral_item_tier": -1, "recipes": []},
            {"id": 9002, "name": "item_tier1_neutral", "neutral_item_tier": 1, "recipes": []},
        ]
        builds = {"n": 0}

        async def _fake_patchlist(*_a, **_kw):
            return [{"patch_number": "7.42", "patch_timestamp": 1795200000}]

        async def _fake_herolist(*_a, **_kw):
            return [{"id": 1}]

        async def _fake_itemlist(*_a, **_kw):
            return list(items_state)

        async def _fake_valve_consts(*_a, **_kw):
            builds["n"] += 1
            itemdata = {
                1: {
                    "id": 1,
                    "name": "item_blink",
                    "name_loc": "Blink",
                    "item_cost": 2250,
                    "item_quality": 1,
                }
            }
            if any(it["id"] == 1999 for it in items_state):
                itemdata[1999] = {
                    "id": 1999,
                    "name": "item_new_relic",
                    "name_loc": "New Relic",
                    "item_cost": 3000,
                    "item_quality": 2,
                }
            return {
                "heroes": [
                    {
                        "id": 1,
                        "name": "npc_dota_hero_antimage",
                        "name_loc": "Anti-Mage",
                        "primary_attr": 1,
                        "attack_capability": 1,
                        "abilities": [],
                        "talents": [],
                    }
                ],
                "itemlist": list(items_state),
                "itemdata": itemdata,
                "abilitylist": [],
                "patch_item_ids": [1999],
            }

        async def _fake_dotaconstants(*_a, **_kw):
            return {}

        monkeypatch.setattr("collector.patch_manager.fetch_valve_patchnotes_list", _fake_patchlist)
        monkeypatch.setattr("collector.patch_manager.fetch_valve_hero_list", _fake_herolist)
        monkeypatch.setattr("collector.patch_manager.fetch_valve_item_list", _fake_itemlist)
        monkeypatch.setattr("collector.patch_manager.fetch_valve_constants", _fake_valve_consts)
        monkeypatch.setattr("collector.patch_manager.fetch_dotaconstants", _fake_dotaconstants)

        pm_drift = PatchManager(
            target_game_version="auto",
            db=db,
            stratz=None,
            hf_storage=hf,  # type: ignore[arg-type]
            http_client=client,
            constants_cache_dir=tmp_path / "c3",
            parquet_dir=tmp_path / "s3",
        )
        await pm_drift.sync_patch(skip_hf_upload=True)
        assert builds["n"] == 1
        # Recipes and neutral items must NOT trigger drift rebuild
        await pm_drift.sync_patch(skip_hf_upload=True)
        assert builds["n"] == 1
        # New non-neutral/non-recipe item triggers rebuild
        items_state.append(
            {
                "id": 1999,
                "name": "item_new_relic",
                "neutral_item_tier": -1,
                "recipes": [{"items": [1]}],
            }
        )
        ctx_rebuilt = await pm_drift.sync_patch(skip_hf_upload=True)
        assert builds["n"] == 2
        assert "1999" in ctx_rebuilt.vocab["items"]["by_id"]

    db.close()
