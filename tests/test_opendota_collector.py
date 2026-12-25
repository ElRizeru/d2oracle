"""Tests for pure OpenDota + Steam + Valve Datafeed collection and historical dataset masking."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pyarrow.parquet as pq
import pytest
import respx

from collector.clients.hf_storage import HFDatasetStorage
from collector.clients.opendota import OpenDotaClient
from collector.config import CollectorSettings
from collector.db import CollectorDB
from collector.discovery import DiscoveryEngine
from collector.main import CollectorRunner
from collector.parquet_writer import write_parquet_shard
from collector.patch_manager import ActivePatchContext, PatchManager
from collector.rate_limit import build_opendota_rate_limiter, build_stratz_rate_limiter
from collector.repair import ShardRepairer
from collector.validator import (
    compute_opendota_lane_outcomes,
    infer_opendota_team_positions,
    validate_and_transform_opendota_match,
)
from shared.constants import PARQUET_SCHEMA_VERSION, VOCAB_SCHEMA_VERSION
from shared.vocab import build_vocab


def _sample_vocab_with_bex_and_742_items() -> dict[str, Any]:
    valve_datafeed = {
        "heroes": [
            {
                "id": hid,
                "name": f"npc_dota_hero_h{hid}" if hid != 150 else "npc_dota_hero_bex",
                "name_loc": f"Hero {hid}" if hid != 150 else "Bex & Bogg",
                "primary_attr": 2 if hid == 150 else 0,
                "attack_capability": 2 if hid == 150 else 1,
                "abilities": (
                    [
                        {
                            "id": 1968,
                            "name": "bex_cosmic_horrors",
                            "name_loc": "Cosmic Horrors",
                            "max_level": 4,
                            "behavior": "48",
                        },
                        {
                            "id": 1970,
                            "name": "bex_eldritch_grasp",
                            "name_loc": "Eldritch Grasp",
                            "max_level": 4,
                            "behavior": "40",
                        },
                        {
                            "id": 1964,
                            "name": "bex_shriek",
                            "name_loc": "Shriek of Shuggoth",
                            "max_level": 4,
                            "behavior": "48",
                        },
                        {
                            "id": 1972,
                            "name": "bex_tendril",
                            "name_loc": "Tendril",
                            "max_level": 1,
                            "ability_is_granted_by_scepter": True,
                            "behavior": "1",
                        },
                        {
                            "id": 1966,
                            "name": "bex_howling_mass",
                            "name_loc": "The Howling Mass",
                            "max_level": 3,
                            "behavior": "4",
                        },
                        {
                            "id": 1967,
                            "name": "bex_engorge",
                            "name_loc": "Engorge",
                            "max_level": 3,
                            "behavior": "8589934661",
                        },
                        {
                            "id": 1971,
                            "name": "bex_madness",
                            "name_loc": "Mouth of Madness",
                            "max_level": 1,
                            "ability_is_innate": True,
                            "behavior": "3",
                        },
                    ]
                    if hid == 150
                    else [
                        {
                            "id": hid * 100 + 1,
                            "name": f"h{hid}_q",
                            "name_loc": "Q",
                            "max_level": 4,
                            "behavior": "4",
                        },
                        {
                            "id": hid * 100 + 2,
                            "name": f"h{hid}_w",
                            "name_loc": "W",
                            "max_level": 4,
                            "behavior": "4",
                        },
                        {
                            "id": hid * 100 + 3,
                            "name": f"h{hid}_e",
                            "name_loc": "E",
                            "max_level": 4,
                            "behavior": "4",
                        },
                        {
                            "id": hid * 100 + 4,
                            "name": f"h{hid}_r",
                            "name_loc": "R",
                            "max_level": 3,
                            "behavior": "4",
                        },
                    ]
                ),
                "talents": [
                    {"id": hid * 1000 + t, "name": f"special_bonus_h{hid}_{t}", "name_loc": f"T{t}"}
                    for t in range(8)
                ],
            }
            for hid in (1, 2, 3, 4, 5, 6, 7, 8, 9, 150)
        ],
        "itemlist": [
            {"id": 1, "name": "item_blink", "name_loc": "Blink Dagger", "neutral_item_tier": -1},
            {
                "id": 50,
                "name": "item_phase_boots",
                "name_loc": "Phase Boots",
                "neutral_item_tier": -1,
                "recipes": [{"items": [29, 2]}],
            },
            {
                "id": 102,
                "name": "item_force_staff",
                "name_loc": "Force Staff",
                "neutral_item_tier": -1,
                "recipes": [{"items": [21, 56]}],
            },
            {
                "id": 609,
                "name": "item_aghanims_shard",
                "name_loc": "Aghanim's Shard",
                "neutral_item_tier": -1,
            },
            {
                "id": 1942,
                "name": "item_bloodslinger",
                "name_loc": "Bloodslinger",
                "neutral_item_tier": -1,
                "recipes": [{"items": [28, 15, 15]}],
            },
            {
                "id": 1953,
                "name": "item_berserkers_sabatons",
                "name_loc": "Sabatons of Mordiggian",
                "neutral_item_tier": -1,
                "recipes": [{"items": [50, 151]}],
            },
        ],
        "itemdata": {
            1: {
                "id": 1,
                "name": "item_blink",
                "name_loc": "Blink Dagger",
                "item_cost": 2250,
                "item_quality": 2,
                "item_neutral_tier": -1,
            },
            50: {
                "id": 50,
                "name": "item_phase_boots",
                "name_loc": "Phase Boots",
                "item_cost": 1500,
                "item_quality": 2,
                "item_neutral_tier": -1,
            },
            102: {
                "id": 102,
                "name": "item_force_staff",
                "name_loc": "Force Staff",
                "item_cost": 2200,
                "item_quality": 2,
                "item_neutral_tier": -1,
            },
            609: {
                "id": 609,
                "name": "item_aghanims_shard",
                "name_loc": "Aghanim's Shard",
                "item_cost": 1400,
                "item_quality": 2,
                "item_neutral_tier": -1,
            },
            1942: {
                "id": 1942,
                "name": "item_bloodslinger",
                "name_loc": "Bloodslinger",
                "item_cost": 925,
                "item_quality": 2,
                "item_neutral_tier": -1,
            },
            1953: {
                "id": 1953,
                "name": "item_berserkers_sabatons",
                "name_loc": "Sabatons of Mordiggian",
                "item_cost": 5950,
                "item_quality": 3,
                "item_neutral_tier": -1,
            },
        },
        "abilitylist": [],
        "patch_item_ids": [1942, 1953],
    }
    return build_vocab(
        {"id": 192, "name": "7.42a", "asOfDateTime": 1795507200},
        None,
        {},
        valve_datafeed=valve_datafeed,
    )


def _make_opendota_match(
    match_id: int = 9135000001,
    *,
    version: int | None = 22,
    start_time: int = 1796500000,
    rank_tier: int | None = 80,
) -> dict[str, Any]:
    rad_specs = [
        # (slot, hero_id, lane, lane_role, is_roam, lh10, g10, x10, purch)
        (
            0,
            1,
            1,
            1,
            False,
            65,
            4200,
            4600,
            [{"time": 420, "key": "phase_boots"}, {"time": 1200, "key": "berserkers_sabatons"}],
        ),
        (
            1,
            2,
            2,
            2,
            False,
            60,
            4400,
            5600,
            [{"time": 360, "key": "bloodslinger"}, {"time": 900, "key": "blink"}],
        ),
        (
            2,
            3,
            3,
            3,
            False,
            52,
            3700,
            4300,
            [{"time": 450, "key": "phase_boots"}, {"time": 880, "key": "blink"}],
        ),
        (
            3,
            150,
            3,
            3,
            True,
            9,
            2000,
            3100,
            [{"time": 750, "key": "force_staff"}, {"time": 1150, "key": "blink"}],
        ),
        (4, 5, 1, 1, False, 6, 1700, 2600, [{"time": 800, "key": "force_staff"}]),
    ]
    dire_specs = [
        (128, 6, 3, 1, False, 50, 3400, 3900, [{"time": 410, "key": "phase_boots"}]),
        (129, 7, 2, 2, False, 38, 3000, 3900, [{"time": 700, "key": "blink"}]),
        (130, 8, 1, 3, False, 45, 3100, 3600, [{"time": 440, "key": "phase_boots"}]),
        (131, 9, 1, 3, False, 8, 1600, 2400, [{"time": 900, "key": "force_staff"}]),
        (132, 4, 3, 1, False, 5, 1500, 2300, [{"time": 950, "key": "force_staff"}]),
    ]
    players: list[dict[str, Any]] = []
    for idx, (slot, hid, lane, lrole, roam, lh10, g10, x10, purch) in enumerate(
        rad_specs + dire_specs
    ):
        abs_arr = (
            [1968, 1970, 1964, 1968, 1968, 1966, 1968, 1970, 1970, 1970, 150000]
            if hid == 150
            else [
                hid * 100 + 1,
                hid * 100 + 2,
                hid * 100 + 3,
                hid * 100 + 1,
                hid * 100 + 1,
                hid * 100 + 4,
            ]
        )
        players.append(
            {
                "player_slot": slot,
                "account_id": 100000 + idx,
                "hero_id": hid,
                "lane": lane,
                "lane_role": lrole,
                "is_roaming": roam,
                "rank_tier": rank_tier,
                "leaver_status": 0,
                "kills": 6,
                "deaths": 3,
                "assists": 10,
                "last_hits": lh10 * 3,
                "denies": 8,
                "gold_per_min": 500 if lh10 >= 30 else 320,
                "xp_per_min": 620 if lh10 >= 30 else 430,
                "net_worth": g10 * 4,
                "level": 20,
                "hero_damage": 18000,
                "tower_damage": 2500,
                "hero_healing": 400,
                "obs_placed": 0 if lh10 >= 30 else 8,
                "sen_placed": 0 if lh10 >= 30 else 10,
                "damage_taken": {
                    "npc_dota_hero_axe": 12000,
                    "npc_dota_hero_bex": 4500,
                    "npc_dota_creep_badguys_melee": 9999,
                },
                "gold_t": [0] * 10 + [g10],
                "xp_t": [0] * 10 + [x10],
                "lh_t": [0] * 10 + [lh10],
                "item_0": 1953 if hid == 1 else (1942 if hid == 2 else 1),
                "item_1": 1 if hid == 2 else (102 if hid == 150 else 50),
                "item_2": 0,
                "item_3": 0,
                "item_4": 0,
                "item_5": 0,
                "item_neutral": 0,
                "purchase_log": purch,
                "ability_upgrades_arr": abs_arr,
            }
        )
    return {
        "match_id": match_id,
        "match_seq_num": match_id + 1000,
        "version": version,
        "start_time": start_time,
        "duration": 2100,
        "radiant_win": True,
        "game_mode": 22,
        "lobby_type": 7,
        "leagueid": 0,
        "radiant_gold_adv": [0] * 10 + [3400],
        "radiant_xp_adv": [0] * 10 + [4100],
        "players": players,
    }


def test_bex_vocab_excludes_hidden_scepter_and_innate() -> None:
    vocab = _sample_vocab_with_bex_and_742_items()
    assert "150" in vocab["heroes"]["by_id"]
    ab_by_id = vocab["abilities"]["by_id"]
    assert ab_by_id["1968"]["is_levelable"] is True
    assert ab_by_id["1970"]["is_levelable"] is True
    assert ab_by_id["1964"]["is_levelable"] is True
    assert ab_by_id["1966"]["is_levelable"] is True
    assert ab_by_id["1966"]["is_ultimate"] is True
    assert ab_by_id["1967"]["is_levelable"] is False  # bex_engorge hidden sub-ability
    assert ab_by_id["1972"]["is_levelable"] is False  # bex_tendril scepter
    assert ab_by_id["1971"]["is_levelable"] is False  # bex_madness innate


def test_opendota_positions_lanes_and_validation() -> None:
    vocab = _sample_vocab_with_bex_and_742_items()
    od_match = _make_opendota_match()

    rad_pos = infer_opendota_team_positions(od_match["players"][:5])
    assert rad_pos == {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}
    dire_pos = infer_opendota_team_positions(od_match["players"][5:])
    assert dire_pos == {128: 1, 129: 2, 130: 3, 131: 4, 132: 5}

    top_out, mid_out, bot_out = compute_opendota_lane_outcomes(od_match["players"])
    assert top_out in ("RADIANT_VICTORY", "TIE")
    assert mid_out in ("RADIANT_STOMP", "RADIANT_VICTORY")
    assert bot_out in ("RADIANT_VICTORY", "RADIANT_STOMP")

    res = validate_and_transform_opendota_match(
        od_match,
        active_gv_id=192,
        active_gv_name="7.42a",
        source="steam_history",
        vocab=vocab,
        min_start_datetime=1795507200,
    )
    assert res.valid is True
    assert res.record is not None
    rec = res.record
    assert rec["positions"] == [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    assert rec["hero_ids"][3] == 150  # Bex at Radiant Pos 4
    assert rec["key_item_ids"][0] == [50, 1953]  # Sabatons recovered!
    assert rec["key_item_ids"][1] == [1942, 1]  # Bloodslinger recovered!
    assert rec["key_item_ids"][3] == [102, 1]  # Bex items intact!
    assert rec["hero_damage_received"][3] == 16500  # npc_dota_hero_* only (excludes creep 9999)
    assert rec["radiant_gold_lead_10m"] == 3400
    assert rec["radiant_xp_lead_10m"] == 4100

    # Fresh unparsed match is retryable; stale (>2h old) unparsed pub is rejected immediately
    unparsed = _make_opendota_match(version=None, start_time=1796500000)
    res_unp = validate_and_transform_opendota_match(
        unparsed,
        active_gv_id=192,
        active_gv_name="7.42a",
        source="steam_history",
        vocab=vocab,
        now_ts=1796500000 + 2100 + 1800,
    )
    assert not res_unp.valid and res_unp.retryable and res_unp.reason == "unparsed"

    res_stale = validate_and_transform_opendota_match(
        unparsed,
        active_gv_id=192,
        active_gv_name="7.42a",
        source="steam_history",
        vocab=vocab,
        now_ts=1796500000 + 2100 + 9000,
    )
    assert not res_stale.valid and not res_stale.retryable and res_stale.reason == "unparsed_stale"

    # Low-rank match rejected
    low_rank = _make_opendota_match(rank_tier=55)
    res_low = validate_and_transform_opendota_match(
        low_rank, active_gv_id=192, active_gv_name="7.42a", source="steam_history", vocab=vocab
    )
    assert not res_low.valid and not res_low.retryable and res_low.reason == "wrong_bracket"


def test_collector_settings_opendota_defaults_and_caps() -> None:
    s = CollectorSettings(hf_token="hf_test", stratz_token="st_test", _env_file=None)
    assert s.collector_backend == "hybrid"
    assert s.enable_shard_repair is True

    s_od = CollectorSettings(collector_backend="opendota", hf_token="hf_test", _env_file=None)
    assert s_od.collector_backend == "opendota"
    assert s_od.stratz_token is None

    with pytest.raises(ValueError, match="OPENDOTA_RPD_LIMIT"):
        CollectorSettings(
            collector_backend="opendota",
            hf_token="hf_test",
            opendota_rpd_limit=5000,
            _env_file=None,
        )

    s_key = CollectorSettings(
        collector_backend="opendota",
        hf_token="hf_test",
        opendota_api_key="od_paid_key",
        opendota_rpm_limit=300,
        opendota_rpd_limit=20000,
        _env_file=None,
    )
    assert s_key.opendota_rpd_limit == 20000


class _FakeHFStorage:
    def __init__(self, manifest: dict[str, Any] | None = None) -> None:
        self.manifest = manifest
        self.uploaded_vocabs: list[tuple[int, str, dict[str, Any]]] = []
        self.manifest_updates: list[tuple[int, str, int, str]] = []

    async def read_latest_manifest(self) -> dict[str, Any] | None:
        return self.manifest

    async def ensure_repo(self) -> None:
        return None

    async def upload_vocab(self, gv_id: int, gv_name: str, vocab: dict[str, Any]) -> str:
        self.uploaded_vocabs.append((gv_id, gv_name, vocab))
        return f"data/gv_{gv_id}_{gv_name}/vocab.json"

    async def update_manifest_for_patch(
        self, gv_id: int, gv_name: str, as_of: int, vocab_path: str
    ) -> dict[str, Any]:
        self.manifest_updates.append((gv_id, gv_name, as_of, vocab_path))
        self.manifest = {
            "schema_version": PARQUET_SCHEMA_VERSION,
            "parquet_schema_version": PARQUET_SCHEMA_VERSION,
            "vocab_schema_version": VOCAB_SCHEMA_VERSION,
            "game_version_id": gv_id,
            "game_version_name": gv_name,
            "as_of_datetime": as_of,
            "vocab_path": vocab_path,
            "shards": [],
        }
        return self.manifest


@pytest.mark.asyncio
async def test_patch_manager_valve_only_preserves_gvid_and_detects_midpatch_hero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = CollectorDB(tmp_path / "state.sqlite3")
    hf = _FakeHFStorage(
        manifest={
            "schema_version": PARQUET_SCHEMA_VERSION,
            "parquet_schema_version": PARQUET_SCHEMA_VERSION,
            "vocab_schema_version": VOCAB_SCHEMA_VERSION,
            "game_version_id": 192,
            "game_version_name": "7.42a",
            "as_of_datetime": 1795507200,
            "vocab_path": "data/gv_192_7.42a/vocab.json",
            "shards": [],
        }
    )

    patches = [{"patch_number": "7.42a", "patch_timestamp": 1795507200}]
    hero_list_state = [{"id": 1}]

    async def _fake_patchlist(*_a: Any, **_kw: Any) -> list[dict[str, Any]]:
        return patches

    async def _fake_herolist(*_a: Any, **_kw: Any) -> list[dict[str, Any]]:
        return list(hero_list_state)

    async def _fake_valve_consts(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "heroes": [
                {
                    "id": h["id"],
                    "name": "npc_dota_hero_bex" if h["id"] == 150 else "npc_dota_hero_antimage",
                    "name_loc": "Bex & Bogg" if h["id"] == 150 else "Anti-Mage",
                    "primary_attr": 2,
                    "attack_capability": 2,
                    "abilities": [
                        {
                            "id": h["id"] * 10 + 1,
                            "name": f"ab_{h['id']}",
                            "name_loc": "Q",
                            "max_level": 4,
                        }
                    ],
                    "talents": [],
                }
                for h in hero_list_state
            ],
            "itemlist": [],
            "itemdata": {},
            "abilitylist": [],
            "patch_item_ids": [],
        }

    async def _fake_dotaconstants(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr("collector.patch_manager.fetch_valve_patchnotes_list", _fake_patchlist)
    monkeypatch.setattr("collector.patch_manager.fetch_valve_hero_list", _fake_herolist)
    monkeypatch.setattr("collector.patch_manager.fetch_valve_constants", _fake_valve_consts)
    monkeypatch.setattr("collector.patch_manager.fetch_dotaconstants", _fake_dotaconstants)

    async with httpx.AsyncClient() as client:
        pm = PatchManager(
            target_game_version="auto",
            db=db,
            stratz=None,
            hf_storage=hf,  # type: ignore[arg-type]
            http_client=client,
            constants_cache_dir=tmp_path / "const",
            parquet_dir=tmp_path / "shards",
        )
        ctx1 = await pm.sync_patch()
        assert ctx1.gv_id == 192
        assert ctx1.gv_name == "7.42a"
        assert "150" not in ctx1.vocab["heroes"]["by_id"]
        assert len(hf.uploaded_vocabs) == 1

        # Valve drops hero 150 mid-patch without bumping 7.42a!
        hero_list_state.append({"id": 150})
        ctx2 = await pm.sync_patch()
        assert ctx2.gv_id == 192
        assert ctx2.switched is False
        assert "150" in ctx2.vocab["heroes"]["by_id"]
        assert len(hf.uploaded_vocabs) == 2

    db.close()


@pytest.mark.asyncio
async def test_collector_runner_pure_opendota_mode(tmp_path: Path) -> None:
    vocab = _sample_vocab_with_bex_and_742_items()
    od_match = _make_opendota_match(match_id=9135000099)
    db = CollectorDB(tmp_path / "runner.sqlite3")
    db.enqueue_matches([(9135000099, "opendota_live_ranked")])

    settings = CollectorSettings(
        collector_backend="opendota",
        hf_token="hf_test",
        sqlite_path=tmp_path / "runner.sqlite3",
        parquet_dir=tmp_path / "shards",
        constants_cache_dir=tmp_path / "const",
        _env_file=None,
    )

    with respx.mock(assert_all_called=False) as router:
        router.get("https://api.opendota.com/api/proMatches").mock(
            return_value=httpx.Response(200, json=[])
        )
        router.get("https://api.opendota.com/api/explorer").mock(
            return_value=httpx.Response(200, json={"rows": []})
        )
        router.get("https://api.opendota.com/api/live").mock(
            return_value=httpx.Response(200, json=[])
        )
        router.get("https://api.opendota.com/api/publicMatches").mock(
            return_value=httpx.Response(200, json=[])
        )
        router.get("https://api.opendota.com/api/matches/9135000099").mock(
            return_value=httpx.Response(200, json=od_match)
        )

        async with httpx.AsyncClient() as http_client:
            od_client = OpenDotaClient(
                rate_limiter=build_opendota_rate_limiter(),
                http_client=http_client,
            )

            class _StubPM:
                def should_check_patch(self, _interval: int) -> bool:
                    return False

                async def sync_patch(self, **_kw: Any) -> Any:
                    from collector.patch_manager import ActivePatchContext

                    return ActivePatchContext(
                        gv_id=192,
                        gv_name="7.42a",
                        as_of_datetime=1795507200,
                        vocab=vocab,
                    )

            discovery = DiscoveryEngine(db=db, stratz=None, opendota=od_client, steam=None)
            runner = CollectorRunner(
                settings=settings,
                db=db,
                stratz=None,
                opendota=od_client,
                hf_storage=_FakeHFStorage(),  # type: ignore[arg-type]
                patch_manager=_StubPM(),  # type: ignore[arg-type]
                discovery=discovery,
                steam=None,
            )
            summary = await runner.run(limit=1, once=True, no_upload=True)

    assert summary.collected == 1
    assert summary.rejected == 0
    assert db.count_buffered_matches(192) == 1
    db.close()


@pytest.mark.asyncio
async def test_shard_repairer_fixes_missing_items_and_bex_via_stratz_and_opendota(
    tmp_path: Path,
) -> None:
    vocab = _sample_vocab_with_bex_and_742_items()
    od_m1 = _make_opendota_match(match_id=9135000101)
    od_m2 = _make_opendota_match(match_id=9135000102)
    r1 = validate_and_transform_opendota_match(
        od_m1, active_gv_id=192, active_gv_name="7.42a", source="bfs", vocab=vocab
    ).record
    r2 = validate_and_transform_opendota_match(
        od_m2, active_gv_id=192, active_gv_name="7.42a", source="bfs", vocab=vocab
    ).record
    assert r1 is not None and r2 is not None

    # Ensure non-corrupted slots have consistent final_items vs key_item_ids in test rows
    for row in (r1, r2):
        for s in range(10):
            k = list(row["key_item_ids"][s])
            row["final_items"][s] = (k + [0] * 7)[:7]

    # Corrupt r1: STRATZ dropped Sabatons (1953) on slot 0 and zeroed Bex dmgRec + skewed xp10m
    r1["key_item_ids"][0] = [50]
    r1["key_item_times"][0] = [420]
    r1["purchase_item_ids"][0] = [50]
    r1["purchase_times"][0] = [420]
    r1["hero_damage_received"][3] = 0
    r1["radiant_xp_lead_10m"] = 9999

    # Corrupt r2: STRATZ dropped Bloodslinger (1942) on slot 1
    r2["key_item_ids"][1] = [1]
    r2["key_item_times"][1] = [900]
    r2["purchase_item_ids"][1] = [1]
    r2["purchase_times"][1] = [900]

    src_dir = tmp_path / "remote_hf"
    shard_file, shard_meta = write_parquet_shard([r1, r2], src_dir)
    shard_repo_path = f"data/gv_192_7.42a/{shard_file.name}"

    class _RepairHF:
        def __init__(self) -> None:
            self.replaced_path: Path | None = None
            self.manifest = {
                "schema_version": PARQUET_SCHEMA_VERSION,
                "parquet_schema_version": PARQUET_SCHEMA_VERSION,
                "vocab_schema_version": VOCAB_SCHEMA_VERSION,
                "game_version_id": 192,
                "game_version_name": "7.42a",
                "as_of_datetime": 1795507200,
                "vocab_path": "data/gv_192_7.42a/vocab.json",
                "shards": [{**shard_meta, "path": shard_repo_path}],
            }

        async def read_latest_manifest(self) -> dict[str, Any]:
            return self.manifest

        async def download_file(self, path_in_repo: str, local_dir: Path) -> Path:
            assert path_in_repo == shard_repo_path
            return shard_file

        async def replace_shard_and_update_manifest(
            self, *, shard_path: Path, **_kw: Any
        ) -> dict[str, Any]:
            dest = tmp_path / "uploaded.parquet"
            dest.write_bytes(shard_path.read_bytes())
            self.replaced_path = dest
            return self.manifest

    class _FakeStratz:
        def __init__(self) -> None:
            self.rate_limiter = build_stratz_rate_limiter()

        async def get_matches_batch(self, match_ids: list[int]) -> Any:
            # STRATZ has fixed 9135000102 (Bloodslinger 1942), still broken on 9135000101
            m2_players = [
                {
                    "playerSlot": r2["player_slots"][i],
                    "heroId": r2["hero_ids"][i],
                    "stats": {
                        "itemPurchases": (
                            [{"itemId": 1942, "time": 360}, {"itemId": 1, "time": 900}]
                            if i == 1
                            else [{"itemId": 1, "time": 600}]
                        )
                    },
                }
                for i in range(10)
            ]
            return SimpleNamespace(
                matches={
                    9135000101: None,
                    9135000102: {
                        "id": 9135000102,
                        "parsedDateTime": 1797000000,
                        "players": m2_players,
                    },
                },
                failed_ids=set(),
            )

    db = CollectorDB(tmp_path / "repair.sqlite3")
    hf = _RepairHF()

    with respx.mock(assert_all_called=False) as router:
        router.get("https://api.opendota.com/api/matches/9135000101").mock(
            return_value=httpx.Response(200, json=od_m1)
        )
        async with httpx.AsyncClient() as http_client:
            od_client = OpenDotaClient(
                rate_limiter=build_opendota_rate_limiter(), http_client=http_client
            )
            repairer = ShardRepairer(
                db=db,
                hf_storage=hf,  # type: ignore[arg-type]
                opendota=od_client,
                stratz=_FakeStratz(),  # type: ignore[arg-type]
            )
            ctx = ActivePatchContext(
                gv_id=192, gv_name="7.42a", as_of_datetime=1795507200, vocab=vocab
            )
            res = await repairer.repair_step(ctx, max_opendota_calls=10, max_shards=1)

    assert res.shards_uploaded == 1
    assert res.repaired_via_stratz == 1
    assert res.repaired_via_opendota == 1
    assert hf.replaced_path is not None

    rebuilt = pq.read_table(hf.replaced_path).to_pylist()
    by_mid = {int(row["match_id"]): row for row in rebuilt}
    assert by_mid[9135000101]["key_item_ids"][0] == [50, 1953]
    assert by_mid[9135000101]["hero_damage_received"][3] == 16500
    assert by_mid[9135000101]["radiant_xp_lead_10m"] == 4100
    assert by_mid[9135000102]["key_item_ids"][1] == [1942, 1]
    assert shard_repo_path in db.get_repaired_shards()
    db.close()


@pytest.mark.asyncio
async def test_shard_repairer_partial_stratz_and_zero_od_budget(tmp_path: Path) -> None:
    vocab = _sample_vocab_with_bex_and_742_items()
    od_m1 = _make_opendota_match(match_id=9135000201)
    r1 = validate_and_transform_opendota_match(
        od_m1, active_gv_id=192, active_gv_name="7.42a", source="bfs", vocab=vocab
    ).record
    assert r1 is not None
    for s in range(10):
        k = list(r1["key_item_ids"][s])
        r1["final_items"][s] = (k + [0] * 7)[:7]
    # Corrupt both Sabatons (1953) on slot 0 and Bex dmg_rec on slot 3.
    r1["key_item_ids"][0] = [50]
    r1["key_item_times"][0] = [420]
    r1["purchase_item_ids"][0] = [50]
    r1["purchase_times"][0] = [420]
    r1["hero_damage_received"][3] = 0

    src_dir = tmp_path / "remote_hf"
    shard_file, shard_meta = write_parquet_shard([r1], src_dir)
    shard_repo_path = f"data/gv_192_7.42a/{shard_file.name}"

    class _RepairHF:
        def __init__(self) -> None:
            self.replaced_path: Path | None = None
            self.manifest = {
                "schema_version": PARQUET_SCHEMA_VERSION,
                "parquet_schema_version": PARQUET_SCHEMA_VERSION,
                "vocab_schema_version": VOCAB_SCHEMA_VERSION,
                "game_version_id": 192,
                "game_version_name": "7.42a",
                "as_of_datetime": 1795507200,
                "vocab_path": "data/gv_192_7.42a/vocab.json",
                "shards": [{**shard_meta, "path": shard_repo_path}],
            }

        async def read_latest_manifest(self) -> dict[str, Any]:
            return self.manifest

        async def download_file(self, path_in_repo: str, local_dir: Path) -> Path:
            return shard_file

        async def replace_shard_and_update_manifest(
            self, *, shard_path: Path, **_kw: Any
        ) -> dict[str, Any]:
            dest = tmp_path / "uploaded.parquet"
            dest.write_bytes(shard_path.read_bytes())
            self.replaced_path = dest
            return self.manifest

    class _PartialStratz:
        def __init__(self) -> None:
            self.rate_limiter = build_stratz_rate_limiter()

        async def get_matches_batch(self, match_ids: list[int]) -> Any:
            players = [
                {
                    "playerSlot": r1["player_slots"][i],
                    "heroId": r1["hero_ids"][i],
                    "stats": {
                        "itemPurchases": (
                            [{"itemId": 50, "time": 420}, {"itemId": 1953, "time": 1200}]
                            if i == 0
                            else [{"itemId": 1, "time": 600}]
                        )
                    },
                }
                for i in range(10)
            ]
            return SimpleNamespace(
                matches={
                    9135000201: {"id": 9135000201, "parsedDateTime": 1797000000, "players": players}
                },
                failed_ids=set(),
            )

    db = CollectorDB(tmp_path / "partial.sqlite3")
    hf = _RepairHF()
    ctx = ActivePatchContext(gv_id=192, gv_name="7.42a", as_of_datetime=1795507200, vocab=vocab)

    with respx.mock(assert_all_called=False) as router:
        router.get("https://api.opendota.com/api/matches/9135000201").mock(
            return_value=httpx.Response(200, json={"match_id": 9135000201, "version": None})
        )
        async with httpx.AsyncClient() as http_client:
            od_client = OpenDotaClient(
                rate_limiter=build_opendota_rate_limiter(), http_client=http_client
            )
            repairer = ShardRepairer(
                db=db,
                hf_storage=hf,  # type: ignore[arg-type]
                opendota=od_client,
                stratz=_PartialStratz(),  # type: ignore[arg-type]
            )
            res = await repairer.repair_step(ctx, max_opendota_calls=5, max_shards=1)

    assert res.repaired_via_stratz == 1
    assert res.repaired_via_opendota == 0
    assert res.unrecoverable == 0
    assert hf.replaced_path is not None
    rebuilt = pq.read_table(hf.replaced_path).to_pylist()
    assert rebuilt[0]["key_item_ids"][0] == [50, 1953]
    row = db._conn.execute(
        "SELECT status FROM repaired_matches WHERE match_id = ?", (9135000201,)
    ).fetchone()
    assert row is not None and row["status"] == "repaired"

    # Zero OpenDota budget still runs STRATZ repair without marking shard clean if OD is needed.
    db2 = CollectorDB(tmp_path / "zero_od.sqlite3")
    hf2 = _RepairHF()
    async with httpx.AsyncClient() as http_client:
        od_client = OpenDotaClient(
            rate_limiter=build_opendota_rate_limiter(), http_client=http_client
        )
        repairer2 = ShardRepairer(
            db=db2,
            hf_storage=hf2,  # type: ignore[arg-type]
            opendota=od_client,
            stratz=_PartialStratz(),  # type: ignore[arg-type]
        )
        res2 = await repairer2.repair_step(ctx, max_opendota_calls=0, max_shards=1)
    assert res2.repaired_via_stratz == 1
    assert res2.shards_uploaded == 1
    assert shard_repo_path not in db2.get_repaired_shards()

    # Stopped-on-quota or max_shards=1 must not keep downloading older shards.
    shard_file_older, shard_meta_older = write_parquet_shard([r1], tmp_path / "remote_hf_2")
    older_repo_path = f"data/gv_192_7.42a/older_{shard_file_older.name}"

    class _NoFixStratz:
        def __init__(self) -> None:
            self.rate_limiter = build_stratz_rate_limiter()

        async def get_matches_batch(self, match_ids: list[int]) -> Any:
            return SimpleNamespace(matches={mid: None for mid in match_ids}, failed_ids=set())

    class _TwoShardHF(_RepairHF):
        def __init__(self) -> None:
            super().__init__()
            self.downloaded: list[str] = []
            self.manifest = {
                **self.manifest,
                "shards": [
                    {**shard_meta_older, "path": older_repo_path},
                    {**shard_meta, "path": shard_repo_path},
                ],
            }

        async def download_file(self, path_in_repo: str, local_dir: Path) -> Path:
            self.downloaded.append(path_in_repo)
            return shard_file if path_in_repo == shard_repo_path else shard_file_older

    db3 = CollectorDB(tmp_path / "quota_stop.sqlite3")
    hf3 = _TwoShardHF()
    od_rl_low = build_opendota_rate_limiter(rpm=50, rpd=10)
    for _ in range(10):
        await od_rl_low.acquire()
    async with httpx.AsyncClient() as http_client:
        od_low = OpenDotaClient(rate_limiter=od_rl_low, http_client=http_client)
        repairer3 = ShardRepairer(
            db=db3,
            hf_storage=hf3,  # type: ignore[arg-type]
            opendota=od_low,
            stratz=_NoFixStratz(),  # type: ignore[arg-type]
        )
        res3 = await repairer3.repair_step(
            ctx, max_opendota_calls=10, max_shards=2, min_opendota_day_reserve=500
        )
    assert res3.shards_scanned == 1
    assert res3.matches_checked == 1
    assert hf3.downloaded == [shard_repo_path]
    db.close()
    db2.close()
    db3.close()


@pytest.mark.asyncio
async def test_replace_shard_fails_loudly_when_missing_from_manifest(tmp_path: Path) -> None:
    shard_path = tmp_path / "matches_1.parquet"
    shard_path.write_bytes(b"parquet")
    storage = HFDatasetStorage(repo_id="rizeru/d2oracle-data", token="fake_hf")

    class _ManifestApi:
        def hf_hub_download(self, **kwargs: Any) -> str:
            manifest_file = tmp_path / "latest.json"
            manifest_file.write_text(
                json.dumps(
                    {
                        "parquet_schema_version": PARQUET_SCHEMA_VERSION,
                        "game_version_id": 192,
                        "game_version_name": "7.42a",
                        "shards": [{"path": "data/gv_192_7.42a/other.parquet", "num_rows": 1}],
                    }
                ),
                encoding="utf-8",
            )
            return str(manifest_file)

    storage._api = _ManifestApi()  # type: ignore[assignment]
    with pytest.raises(ValueError, match="not found in compatible manifest"):
        await storage.replace_shard_and_update_manifest(
            gv_id=192,
            gv_name="7.42a",
            as_of_datetime=1795507200,
            path_in_repo="data/gv_192_7.42a/missing.parquet",
            shard_path=shard_path,
            shard_meta={"num_rows": 1},
            commit_message="repair",
        )


def test_get_repaired_shards_raises_on_corrupt_json(tmp_path: Path) -> None:
    db = CollectorDB(tmp_path / "corrupt.sqlite3")
    db.set_meta("repaired_shards", "{bad json")
    with pytest.raises(json.JSONDecodeError):
        db.get_repaired_shards()
    db.close()


@pytest.mark.asyncio
async def test_opendota_redacts_api_key_in_http_status_error_and_skips_400_retry() -> None:
    secret = "SUPER_SECRET_OD_KEY_42"
    with respx.mock(assert_all_called=False) as router:
        route_401 = router.get("https://api.opendota.com/api/matches/100").mock(
            return_value=httpx.Response(401, text="Unauthorized")
        )
        route_400 = router.get("https://api.opendota.com/api/matches/101").mock(
            return_value=httpx.Response(400, text="Bad Request")
        )
        async with httpx.AsyncClient() as http_client:
            od = OpenDotaClient(
                rate_limiter=build_opendota_rate_limiter(has_api_key=True),
                http_client=http_client,
                api_key=secret,
            )
            with pytest.raises(httpx.HTTPStatusError) as exc_401:
                await od.get_match(100)
            assert exc_401.value.response.status_code == 401
            assert secret not in str(exc_401.value.request.url)
            assert secret not in str(exc_401.value)
            assert route_401.call_count == 1

            with pytest.raises(httpx.HTTPStatusError) as exc_400:
                await od.get_match(101)
            assert exc_400.value.response.status_code == 400
            assert secret not in str(exc_400.value.request.url)
            assert route_400.call_count == 1


@pytest.mark.asyncio
async def test_shard_repairer_reraises_auth_errors_and_deduplicates_commit_count(
    tmp_path: Path,
) -> None:
    from collector.clients.stratz import StratzGraphQLError

    vocab = _sample_vocab_with_bex_and_742_items()
    od_m1 = _make_opendota_match(match_id=9135000301)
    r1 = validate_and_transform_opendota_match(
        od_m1, active_gv_id=192, active_gv_name="7.42a", source="bfs", vocab=vocab
    ).record
    assert r1 is not None
    for s in range(10):
        k = list(r1["key_item_ids"][s])
        r1["final_items"][s] = (k + [0] * 7)[:7]
    r1["key_item_ids"][0] = [50]
    r1["key_item_times"][0] = [420]
    r1["purchase_item_ids"][0] = [50]
    r1["purchase_times"][0] = [420]
    r1["hero_damage_received"][3] = 0

    src_dir = tmp_path / "remote_hf"
    shard_file, shard_meta = write_parquet_shard([r1], src_dir)
    shard_repo_path = f"data/gv_192_7.42a/{shard_file.name}"

    class _RepairHF:
        def __init__(self) -> None:
            self.commit_messages: list[str] = []
            self.manifest = {
                "schema_version": PARQUET_SCHEMA_VERSION,
                "parquet_schema_version": PARQUET_SCHEMA_VERSION,
                "vocab_schema_version": VOCAB_SCHEMA_VERSION,
                "game_version_id": 192,
                "game_version_name": "7.42a",
                "as_of_datetime": 1795507200,
                "vocab_path": "data/gv_192_7.42a/vocab.json",
                "shards": [{**shard_meta, "path": shard_repo_path}],
            }

        async def read_latest_manifest(self) -> dict[str, Any]:
            return self.manifest

        async def download_file(self, path_in_repo: str, local_dir: Path) -> Path:
            return shard_file

        async def replace_shard_and_update_manifest(
            self, *, commit_message: str, **_kw: Any
        ) -> dict[str, Any]:
            self.commit_messages.append(commit_message)
            return self.manifest

    class _PartialStratz:
        def __init__(self) -> None:
            self.rate_limiter = build_stratz_rate_limiter()

        async def get_matches_batch(self, match_ids: list[int]) -> Any:
            players = [
                {
                    "playerSlot": r1["player_slots"][i],
                    "heroId": r1["hero_ids"][i],
                    "stats": {
                        "itemPurchases": (
                            [{"itemId": 50, "time": 420}, {"itemId": 1953, "time": 1200}]
                            if i == 0
                            else [{"itemId": 1, "time": 600}]
                        )
                    },
                }
                for i in range(10)
            ]
            return SimpleNamespace(
                matches={
                    9135000301: {"id": 9135000301, "parsedDateTime": 1797000000, "players": players}
                },
                failed_ids=set(),
            )

    class _AuthFailStratz:
        def __init__(self) -> None:
            self.rate_limiter = build_stratz_rate_limiter()

        async def get_matches_batch(self, match_ids: list[int]) -> Any:
            raise StratzGraphQLError("STRATZ HTTP 401: Unauthorized")

    ctx = ActivePatchContext(gv_id=192, gv_name="7.42a", as_of_datetime=1795507200, vocab=vocab)

    # 1. Partial STRATZ + OD fix on the same match counts as 1 match in commit message and matches_checked
    db1 = CollectorDB(tmp_path / "dedup.sqlite3")
    hf1 = _RepairHF()
    with respx.mock(assert_all_called=False) as router:
        router.get("https://api.opendota.com/api/matches/9135000301").mock(
            return_value=httpx.Response(200, json=od_m1)
        )
        async with httpx.AsyncClient() as http_client:
            od = OpenDotaClient(rate_limiter=build_opendota_rate_limiter(), http_client=http_client)
            repairer = ShardRepairer(
                db=db1,
                hf_storage=hf1,  # type: ignore[arg-type]
                opendota=od,
                stratz=_PartialStratz(),  # type: ignore[arg-type]
            )
            res = await repairer.repair_step(ctx, max_opendota_calls=5, max_shards=1)
    assert res.repaired_via_stratz == 1
    assert res.repaired_via_opendota == 1
    assert res.matches_checked == 1
    assert hf1.commit_messages[0].startswith("Repair 1 matches in ")
    db1.close()

    # 2. STRATZ 401 and OpenDota 403 both propagate immediately
    db2 = CollectorDB(tmp_path / "stratz_401.sqlite3")
    async with httpx.AsyncClient() as http_client:
        od = OpenDotaClient(rate_limiter=build_opendota_rate_limiter(), http_client=http_client)
        repairer_s = ShardRepairer(
            db=db2,
            hf_storage=_RepairHF(),  # type: ignore[arg-type]
            opendota=od,
            stratz=_AuthFailStratz(),  # type: ignore[arg-type]
        )
        with pytest.raises(StratzGraphQLError, match="HTTP 401"):
            await repairer_s.repair_step(ctx, max_opendota_calls=5, max_shards=1)
    db2.close()

    db3 = CollectorDB(tmp_path / "od_403.sqlite3")
    with respx.mock(assert_all_called=False) as router:
        router.get("https://api.opendota.com/api/matches/9135000301").mock(
            return_value=httpx.Response(403, text="Forbidden")
        )
        async with httpx.AsyncClient() as http_client:
            od = OpenDotaClient(rate_limiter=build_opendota_rate_limiter(), http_client=http_client)
            repairer_o = ShardRepairer(
                db=db3,
                hf_storage=_RepairHF(),  # type: ignore[arg-type]
                opendota=od,
                stratz=None,
            )
            with pytest.raises(httpx.HTTPStatusError) as exc_403:
                await repairer_o.repair_step(ctx, max_opendota_calls=5, max_shards=1)
            assert exc_403.value.response.status_code == 403
    db3.close()


@pytest.mark.asyncio
async def test_background_repair_runs_with_stratz_when_opendota_quota_low(tmp_path: Path) -> None:
    from collector.config import CollectorSettings
    from collector.main import CollectorRunner

    od_rl = build_opendota_rate_limiter(rpm=50, rpd=10)
    for _ in range(10):
        await od_rl.acquire()
    stratz_rl = build_stratz_rate_limiter()
    calls: list[dict[str, int]] = []

    class _FakeRepairer:
        async def repair_step(self, _ctx: Any, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return None

    async with httpx.AsyncClient() as http_client:
        od = OpenDotaClient(rate_limiter=od_rl, http_client=http_client)
        runner = CollectorRunner(
            settings=CollectorSettings(
                collector_backend="hybrid",
                enable_shard_repair=True,
                stratz_token="dummy",  # type: ignore[arg-type]
                steam_api_key="dummy",  # type: ignore[arg-type]
                hf_token="dummy",  # type: ignore[arg-type]
                _env_file=None,
            ),
            db=CollectorDB(tmp_path / "bg.sqlite3"),
            stratz=SimpleNamespace(rate_limiter=stratz_rl),  # type: ignore[arg-type]
            opendota=od,
            hf_storage=SimpleNamespace(),  # type: ignore[arg-type]
            patch_manager=SimpleNamespace(),  # type: ignore[arg-type]
            discovery=SimpleNamespace(),  # type: ignore[arg-type]
        )
        runner._repairer = _FakeRepairer()  # type: ignore[assignment]
        ctx = ActivePatchContext(gv_id=192, gv_name="7.42a", as_of_datetime=1795507200, vocab={})
        await runner._maybe_run_background_repair(
            ctx,
            dry_run=False,
            once=False,
            no_upload=False,
            max_opendota_calls=50,
            min_opendota_day_reserve=500,
        )
        runner.db.close()

    assert len(calls) == 1
    assert calls[0]["min_stratz_day_reserve"] == 1500


@pytest.mark.asyncio
async def test_shard_repairer_stratz_checked_avoids_spin_loop_and_streams_clean_parity(
    tmp_path: Path,
) -> None:
    from shared.constants import PARQUET_ARROW_SCHEMA

    vocab = _sample_vocab_with_bex_and_742_items()
    od_clean = _make_opendota_match(match_id=9135000401)
    od_broken = _make_opendota_match(match_id=9135000402)
    r_clean = validate_and_transform_opendota_match(
        od_clean, active_gv_id=192, active_gv_name="7.42a", source="bfs", vocab=vocab
    ).record
    r_broken = validate_and_transform_opendota_match(
        od_broken, active_gv_id=192, active_gv_name="7.42a", source="bfs", vocab=vocab
    ).record
    assert r_clean is not None and r_broken is not None

    for row in (r_clean, r_broken):
        for s in range(10):
            k = list(row["key_item_ids"][s])
            row["final_items"][s] = (k + [0] * 7)[:7]

    # Only r_broken has missing Sabatons (1953) + zeroed Bex damage received.
    r_broken["key_item_ids"][0] = [50]
    r_broken["key_item_times"][0] = [420]
    r_broken["purchase_item_ids"][0] = [50]
    r_broken["purchase_times"][0] = [420]
    r_broken["hero_damage_received"][3] = 0

    src_dir = tmp_path / "remote_hf"
    shard_file, shard_meta = write_parquet_shard([r_clean, r_broken], src_dir)
    shard_repo_path = f"data/gv_192_7.42a/{shard_file.name}"

    class _TrackingHF:
        def __init__(self) -> None:
            self.downloads = 0
            self.replaced_path: Path | None = None
            self.manifest = {
                "schema_version": PARQUET_SCHEMA_VERSION,
                "parquet_schema_version": PARQUET_SCHEMA_VERSION,
                "vocab_schema_version": VOCAB_SCHEMA_VERSION,
                "game_version_id": 192,
                "game_version_name": "7.42a",
                "as_of_datetime": 1795507200,
                "vocab_path": "data/gv_192_7.42a/vocab.json",
                "shards": [{**shard_meta, "path": shard_repo_path}],
            }

        async def read_latest_manifest(self) -> dict[str, Any]:
            return self.manifest

        async def download_file(self, path_in_repo: str, local_dir: Path) -> Path:
            self.downloads += 1
            return shard_file

        async def replace_shard_and_update_manifest(
            self, *, shard_path: Path, **_kw: Any
        ) -> dict[str, Any]:
            dest = tmp_path / "rebuilt_stream.parquet"
            dest.write_bytes(shard_path.read_bytes())
            self.replaced_path = dest
            return self.manifest

    class _CountingNoFixStratz:
        def __init__(self) -> None:
            self.rate_limiter = build_stratz_rate_limiter()
            self.calls: list[list[int]] = []

        async def get_matches_batch(self, match_ids: list[int]) -> Any:
            self.calls.append(list(match_ids))
            return SimpleNamespace(matches={mid: None for mid in match_ids}, failed_ids=set())

    db = CollectorDB(tmp_path / "stratz_checked.sqlite3")
    hf = _TrackingHF()
    stratz = _CountingNoFixStratz()
    ctx = ActivePatchContext(gv_id=192, gv_name="7.42a", as_of_datetime=1795507200, vocab=vocab)

    # 1. STRATZ-only run (max_opendota_calls=0) records 'stratz_checked' on match & shard
    with respx.mock(assert_all_called=False) as router:
        router.get("https://api.opendota.com/api/matches/9135000402").mock(
            return_value=httpx.Response(200, json=od_broken)
        )
        async with httpx.AsyncClient() as http_client:
            od = OpenDotaClient(rate_limiter=build_opendota_rate_limiter(), http_client=http_client)
            repairer = ShardRepairer(
                db=db,
                hf_storage=hf,  # type: ignore[arg-type]
                opendota=od,
                stratz=stratz,  # type: ignore[arg-type]
            )
            res1 = await repairer.repair_step(ctx, max_opendota_calls=0, max_shards=1)
            assert res1.shards_scanned == 1
            assert res1.matches_checked == 1
            assert stratz.calls == [[9135000402]]
            assert db.get_repaired_match_statuses([9135000402]) == {9135000402: "stratz_checked"}
            assert shard_repo_path in db.get_stratz_checked_shards()
            assert shard_repo_path not in db.get_repaired_shards()

            # 2. Second STRATZ-only run skips the shard immediately without downloading (no spin-loop)
            res2 = await repairer.repair_step(ctx, max_opendota_calls=0, max_shards=1)
            assert res2.shards_scanned == 0
            assert hf.downloads == 1
            assert len(stratz.calls) == 1

            # 3. OpenDota-enabled run skips redundant STRATZ call, repairs via OD, preserves clean row
            res3 = await repairer.repair_step(ctx, max_opendota_calls=5, max_shards=1)
            assert res3.shards_scanned == 1
            assert res3.repaired_via_opendota == 1
            assert res3.shards_uploaded == 1
            assert len(stratz.calls) == 1  # STRATZ NOT re-called for 'stratz_checked' match
            assert shard_repo_path in db.get_repaired_shards()

    assert hf.replaced_path is not None
    tbl = pq.read_table(hf.replaced_path)
    assert tbl.schema.equals(PARQUET_ARROW_SCHEMA)
    rows_out = {int(r["match_id"]): r for r in tbl.to_pylist()}
    assert rows_out[9135000401] == r_clean
    assert rows_out[9135000402]["key_item_ids"][0] == [50, 1953]
    assert rows_out[9135000402]["hero_damage_received"][3] == 16500
    db.close()


def test_trusted_live_watch_tab_match_with_partial_immortal_ranks() -> None:
    vocab = _sample_vocab_with_bex_and_742_items()

    # 3 visible Immortal ranks (80) + 7 hidden (None) on trusted Watch-tab source -> accepted
    m_partial_immortal = _make_opendota_match(match_id=9135000501, rank_tier=None)
    for idx in (0, 2, 5):
        m_partial_immortal["players"][idx]["rank_tier"] = 80
    res_live = validate_and_transform_opendota_match(
        m_partial_immortal,
        active_gv_id=192,
        active_gv_name="7.42a",
        source="steam_live_ranked",
        vocab=vocab,
        min_start_datetime=1795507200,
    )
    assert res_live.valid is True

    # Same partial ranks on non-trusted source (steam_history) -> rejected (< 5 known ranks)
    res_untrusted = validate_and_transform_opendota_match(
        m_partial_immortal,
        active_gv_id=192,
        active_gv_name="7.42a",
        source="steam_history",
        vocab=vocab,
        min_start_datetime=1795507200,
    )
    assert not res_untrusted.valid and res_untrusted.reason == "wrong_bracket"

    # Trusted Watch-tab match containing a low-rank player (55) -> rejected
    m_mixed = _make_opendota_match(match_id=9135000502, rank_tier=None)
    m_mixed["players"][0]["rank_tier"] = 80
    m_mixed["players"][1]["rank_tier"] = 80
    m_mixed["players"][2]["rank_tier"] = 55
    res_mixed = validate_and_transform_opendota_match(
        m_mixed,
        active_gv_id=192,
        active_gv_name="7.42a",
        source="opendota_live_ranked",
        vocab=vocab,
        min_start_datetime=1795507200,
    )
    assert not res_mixed.valid and res_mixed.reason == "wrong_bracket"
