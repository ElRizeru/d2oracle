"""Tests for pure OpenDota + Steam + Valve Datafeed collection and historical dataset masking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from collector.clients.opendota import OpenDotaClient
from collector.config import CollectorSettings
from collector.db import CollectorDB
from collector.discovery import DiscoveryEngine
from collector.main import CollectorRunner
from collector.patch_manager import PatchManager
from collector.rate_limit import build_opendota_rate_limiter
from collector.validator import (
    compute_opendota_lane_outcomes,
    infer_opendota_team_positions,
    validate_and_transform_opendota_match,
)
from shared.constants import PARQUET_SCHEMA_VERSION, VOCAB_SCHEMA_VERSION
from shared.vocab import build_vocab
from training.dataset import (
    PAD_ITEM_ID,
    DotaDraftDataset,
    VocabIndex,
)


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
                        {"id": 1968, "name": "bex_cosmic_horrors", "name_loc": "Cosmic Horrors", "max_level": 4, "behavior": "48"},
                        {"id": 1970, "name": "bex_eldritch_grasp", "name_loc": "Eldritch Grasp", "max_level": 4, "behavior": "40"},
                        {"id": 1964, "name": "bex_shriek", "name_loc": "Shriek of Shuggoth", "max_level": 4, "behavior": "48"},
                        {"id": 1972, "name": "bex_tendril", "name_loc": "Tendril", "max_level": 1, "ability_is_granted_by_scepter": True, "behavior": "1"},
                        {"id": 1966, "name": "bex_howling_mass", "name_loc": "The Howling Mass", "max_level": 3, "behavior": "4"},
                        {"id": 1967, "name": "bex_engorge", "name_loc": "Engorge", "max_level": 3, "behavior": "8589934661"},
                        {"id": 1971, "name": "bex_madness", "name_loc": "Mouth of Madness", "max_level": 1, "ability_is_innate": True, "behavior": "3"},
                    ]
                    if hid == 150
                    else [
                        {"id": hid * 100 + 1, "name": f"h{hid}_q", "name_loc": "Q", "max_level": 4, "behavior": "4"},
                        {"id": hid * 100 + 2, "name": f"h{hid}_w", "name_loc": "W", "max_level": 4, "behavior": "4"},
                        {"id": hid * 100 + 3, "name": f"h{hid}_e", "name_loc": "E", "max_level": 4, "behavior": "4"},
                        {"id": hid * 100 + 4, "name": f"h{hid}_r", "name_loc": "R", "max_level": 3, "behavior": "4"},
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
            {"id": 50, "name": "item_phase_boots", "name_loc": "Phase Boots", "neutral_item_tier": -1, "recipes": [{"items": [29, 2]}]},
            {"id": 102, "name": "item_force_staff", "name_loc": "Force Staff", "neutral_item_tier": -1, "recipes": [{"items": [21, 56]}]},
            {"id": 609, "name": "item_aghanims_shard", "name_loc": "Aghanim's Shard", "neutral_item_tier": -1},
            {"id": 1942, "name": "item_bloodslinger", "name_loc": "Bloodslinger", "neutral_item_tier": -1, "recipes": [{"items": [28, 15, 15]}]},
            {"id": 1953, "name": "item_berserkers_sabatons", "name_loc": "Sabatons of Mordiggian", "neutral_item_tier": -1, "recipes": [{"items": [50, 151]}]},
        ],
        "itemdata": {
            1: {"id": 1, "name": "item_blink", "name_loc": "Blink Dagger", "item_cost": 2250, "item_quality": 2, "item_neutral_tier": -1},
            50: {"id": 50, "name": "item_phase_boots", "name_loc": "Phase Boots", "item_cost": 1500, "item_quality": 2, "item_neutral_tier": -1},
            102: {"id": 102, "name": "item_force_staff", "name_loc": "Force Staff", "item_cost": 2200, "item_quality": 2, "item_neutral_tier": -1},
            609: {"id": 609, "name": "item_aghanims_shard", "name_loc": "Aghanim's Shard", "item_cost": 1400, "item_quality": 2, "item_neutral_tier": -1},
            1942: {"id": 1942, "name": "item_bloodslinger", "name_loc": "Bloodslinger", "item_cost": 925, "item_quality": 2, "item_neutral_tier": -1},
            1953: {"id": 1953, "name": "item_berserkers_sabatons", "name_loc": "Sabatons of Mordiggian", "item_cost": 5950, "item_quality": 3, "item_neutral_tier": -1},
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
        (0, 1, 1, 1, False, 65, 4200, 4600, [{"time": 420, "key": "phase_boots"}, {"time": 1200, "key": "berserkers_sabatons"}]),
        (1, 2, 2, 2, False, 60, 4400, 5600, [{"time": 360, "key": "bloodslinger"}, {"time": 900, "key": "blink"}]),
        (2, 3, 3, 3, False, 52, 3700, 4300, [{"time": 450, "key": "phase_boots"}, {"time": 880, "key": "blink"}]),
        (3, 150, 3, 3, True, 9, 2000, 3100, [{"time": 750, "key": "force_staff"}, {"time": 1150, "key": "blink"}]),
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
    for idx, (slot, hid, lane, lrole, roam, lh10, g10, x10, purch) in enumerate(rad_specs + dire_specs):
        abs_arr = (
            [1968, 1970, 1964, 1968, 1968, 1966, 1968, 1970, 1970, 1970, 150000]
            if hid == 150
            else [hid * 100 + 1, hid * 100 + 2, hid * 100 + 3, hid * 100 + 1, hid * 100 + 1, hid * 100 + 4]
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
    s = CollectorSettings(hf_token="hf_test", _env_file=None)
    assert s.collector_backend == "opendota"
    assert s.stratz_token is None

    with pytest.raises(ValueError, match="OPENDOTA_RPD_LIMIT"):
        CollectorSettings(hf_token="hf_test", opendota_rpd_limit=5000, _env_file=None)

    s_key = CollectorSettings(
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
                    "abilities": [{"id": h["id"] * 10 + 1, "name": f"ab_{h['id']}", "name_loc": "Q", "max_level": 4}],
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


def test_training_dataset_masks_incomplete_stratz_items_and_broken_bex() -> None:
    vocab = _sample_vocab_with_bex_and_742_items()
    v_idx = VocabIndex(vocab)
    res = validate_and_transform_opendota_match(
        _make_opendota_match(),
        active_gv_id=192,
        active_gv_name="7.42a",
        source="bfs",
        vocab=vocab,
    )
    assert res.valid and res.record is not None
    row = json.loads(json.dumps(res.record))

    # Simulate historical STRATZ dropping Sabatons (1953) on slot 0 while keeping Shard (609) on slot 4
    row["key_item_ids"][0] = [50]
    row["key_item_times"][0] = [420]
    row["final_items"][4] = [102, 609, 0, 0, 0, 0, 0]  # 609 Aghanim's Shard (non-purchasable Tormentor)
    # Simulate historical STRATZ Bex (slot 3) with hero_damage_received == 0
    row["hero_damage_received"][3] = 0

    ds = DotaDraftDataset([row], v_idx, max_item_len=8)
    sample = ds[0]

    # Slot 0: missing 1953 -> entire item target masked to PAD and item_time_mask == 0
    assert (sample["item_target_ids"][0] == PAD_ITEM_ID).all()
    assert float(sample["item_time_mask"][0].sum()) == 0.0

    # Slot 1: Bloodslinger (1942) present in both final_items & key_item_ids -> unmasked!
    assert int(sample["item_target_ids"][1, 0]) != PAD_ITEM_ID
    assert float(sample["item_time_mask"][1].sum()) == 2.0

    # Slot 4: Tormentor Shard (609) missing from key_item_ids does NOT mask slot 4!
    assert int(sample["item_target_ids"][4, 0]) != PAD_ITEM_ID

    # Slot 3 (broken STRATZ Bex dmg_rec==0): dmg_taken rate masked, Radiant dmg_taken share masked, xp_lead_10m masked
    assert float(sample["combat_rate_mask"][3, 2]) == 0.0
    assert float(sample["combat_share_mask"][0, 2]) == 0.0
    assert float(sample["lead10_mask"][0]) == 1.0  # gold_lead_10m still intact
    assert float(sample["lead10_mask"][1]) == 0.0  # xp_lead_10m masked due to broken STRATZ Bex
