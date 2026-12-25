"""Fetch and cache Valve official Dota 2 datafeed constants and patch notes."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from shared.constants import DOTA2_DATAFEED_BASE_URL
from shared.dotaconstants import atomic_write_text

logger = logging.getLogger(__name__)
_MAX_PARTIAL_MISSING_RATIO = 0.15
_MIN_PARTIAL_MISSING_COUNT = 5


class ValveDatafeedTransientError(RuntimeError):
    """Retryable HTTP error from Valve Dota 2 datafeed."""


DATAFEED_FETCH_ERRORS: tuple[type[Exception], ...] = (
    ValveDatafeedTransientError,
    httpx.HTTPError,
    ValueError,
    KeyError,
    TypeError,
    OSError,
)


async def _get_datafeed_json(
    client: httpx.AsyncClient,
    endpoint: str,
    *,
    params: dict[str, Any] | None = None,
    base_url: str = DOTA2_DATAFEED_BASE_URL,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"
    async for attempt in AsyncRetrying(
        retry=retry_if_exception_type(
            (ValveDatafeedTransientError, httpx.TransportError, httpx.TimeoutException)
        ),
        stop=stop_after_attempt(4),
        wait=wait_exponential_jitter(multiplier=0.5, max=10.0),
        reraise=True,
    ):
        with attempt:
            resp = await client.get(url, params=params, timeout=30.0)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise ValveDatafeedTransientError(
                    f"Valve datafeed {endpoint} returned HTTP {resp.status_code}"
                )
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object from {url}, got {type(payload).__name__}")
            return payload

    raise AssertionError("Unreachable retry termination")


def _write_cache_json(cache_subdir: Path | None, filename: str, data: Any) -> None:
    if cache_subdir is None:
        return
    atomic_write_text(cache_subdir / filename, json.dumps(data, ensure_ascii=False))


def _read_cache_json(cache_subdir: Path | None, filename: str) -> Any | None:
    if cache_subdir is None:
        return None
    path = cache_subdir / filename
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_cache_dict_safe(cache_subdir: Path | None, filename: str) -> dict[str, Any]:
    try:
        cached = _read_cache_json(cache_subdir, filename)
    except (OSError, ValueError):
        return {}
    return cached if isinstance(cached, dict) else {}


def _extract_result_data(payload: dict[str, Any], endpoint: str) -> dict[str, Any]:
    """Return nested payload['result']['data'] dict, raising ValueError on non-dict shapes."""
    result = payload.get("result")
    if result is None:
        return {}
    if not isinstance(result, dict):
        raise ValueError(f"Valve {endpoint} 'result' must be a dict, got {type(result).__name__}")
    data = result.get("data")
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(
            f"Valve {endpoint} 'result.data' must be a dict, got {type(data).__name__}"
        )
    return data


async def fetch_valve_patchnotes_list(
    client: httpx.AsyncClient,
    *,
    cache_dir: Path | None = None,
    base_url: str = DOTA2_DATAFEED_BASE_URL,
) -> list[dict[str, Any]]:
    """Fetch official Dota 2 patch list (patch_number, patch_name, patch_timestamp)."""
    cache_subdir = cache_dir / "valve_datafeed" if cache_dir is not None else None
    try:
        payload = await _get_datafeed_json(
            client,
            "patchnoteslist",
            params={"language": "english"},
            base_url=base_url,
        )
        patches = payload.get("patches")
        if patches is None:
            patches = _extract_result_data(payload, "patchnoteslist").get("patches")
        if not isinstance(patches, list):
            raise ValueError("Valve patchnoteslist response missing 'patches' list")
        clean = [p for p in patches if isinstance(p, dict)]
        _write_cache_json(cache_subdir, "patchnoteslist.json", clean)
        return clean
    except DATAFEED_FETCH_ERRORS as exc:
        cached = _read_cache_json(cache_subdir, "patchnoteslist.json")
        if isinstance(cached, list):
            logger.warning("Failed to fetch Valve patchnoteslist (%s); falling back to cache", exc)
            return cached
        raise


async def fetch_valve_patchnotes(
    client: httpx.AsyncClient,
    version: str,
    *,
    cache_dir: Path | None = None,
    base_url: str = DOTA2_DATAFEED_BASE_URL,
) -> dict[str, Any]:
    """Fetch official Dota 2 patchnotes JSON for a specific patch version string."""
    cache_subdir = cache_dir / "valve_datafeed" if cache_dir is not None else None
    safe_ver = "".join(c if c.isalnum() or c in "._-" else "_" for c in version.strip())
    cache_file = f"patchnotes_{safe_ver}.json"
    try:
        payload = await _get_datafeed_json(
            client,
            "patchnotes",
            params={"version": version, "language": "english"},
            base_url=base_url,
        )
        _write_cache_json(cache_subdir, cache_file, payload)
        return payload
    except DATAFEED_FETCH_ERRORS as exc:
        cached = _read_cache_json(cache_subdir, cache_file)
        if isinstance(cached, dict):
            logger.warning(
                "Failed to fetch Valve patchnotes for %s (%s); falling back to cache",
                version,
                exc,
            )
            return cached
        raise


async def _fetch_hero_list(
    client: httpx.AsyncClient,
    cache_subdir: Path | None,
    base_url: str,
) -> list[dict[str, Any]]:
    try:
        payload = await _get_datafeed_json(
            client, "herolist", params={"language": "english"}, base_url=base_url
        )
        heroes = _extract_result_data(payload, "herolist").get("heroes")
        if not isinstance(heroes, list):
            raise ValueError("Valve herolist response missing 'result.data.heroes'")
        clean = [h for h in heroes if isinstance(h, dict) and h.get("id") is not None]
        _write_cache_json(cache_subdir, "herolist.json", clean)
        return clean
    except DATAFEED_FETCH_ERRORS as exc:
        cached = _read_cache_json(cache_subdir, "herolist.json")
        if isinstance(cached, list):
            logger.warning("Failed to fetch Valve herolist (%s); using cache", exc)
            return cached
        raise


async def fetch_valve_hero_list(
    client: httpx.AsyncClient,
    *,
    cache_dir: Path | None = None,
    base_url: str = DOTA2_DATAFEED_BASE_URL,
) -> list[dict[str, Any]]:
    """Fetch official Dota 2 hero list (lightweight single-request catalog check)."""
    cache_subdir = cache_dir / "valve_datafeed" if cache_dir is not None else None
    return await _fetch_hero_list(client, cache_subdir, base_url)


async def fetch_valve_item_list(
    client: httpx.AsyncClient,
    *,
    cache_dir: Path | None = None,
    base_url: str = DOTA2_DATAFEED_BASE_URL,
) -> list[dict[str, Any]]:
    """Fetch official Dota 2 item list (lightweight single-request catalog check)."""
    cache_subdir = cache_dir / "valve_datafeed" if cache_dir is not None else None
    return await _fetch_item_list(client, cache_subdir, base_url)


async def _fetch_all_herodata(
    client: httpx.AsyncClient,
    hero_list: list[dict[str, Any]],
    cache_subdir: Path | None,
    base_url: str,
    max_concurrency: int,
    *,
    sem: asyncio.Semaphore | None = None,
) -> list[dict[str, Any]]:
    gate = sem if sem is not None else asyncio.Semaphore(max(1, int(max_concurrency)))

    async def _one(hero_id: int) -> dict[str, Any] | None:
        async with gate:
            payload = await _get_datafeed_json(
                client,
                "herodata",
                params={"language": "english", "hero_id": int(hero_id)},
                base_url=base_url,
            )
            heroes = _extract_result_data(payload, "herodata").get("heroes")
            if heroes is not None and not isinstance(heroes, list):
                raise ValueError(
                    f"Valve herodata 'heroes' must be a list, got {type(heroes).__name__}"
                )
            return heroes[0] if heroes and isinstance(heroes[0], dict) else None

    hero_ids = [int(h["id"]) for h in hero_list]
    existing_cache = _read_cache_dict_safe(cache_subdir, "herodata_by_id.json")

    raw_results = await asyncio.gather(
        *(_one(hid) for hid in hero_ids),
        return_exceptions=True,
    )
    by_id_int: dict[int, dict[str, Any]] = {}
    failed_ids: list[int] = []
    for hid, res in zip(hero_ids, raw_results, strict=True):
        if isinstance(res, BaseException):
            if not isinstance(res, Exception):
                raise res
            logger.warning(
                "Valve herodata fetch failed for hero_id=%d (%s); retrying once",
                hid,
                res,
            )
            failed_ids.append(hid)
        elif res is not None and res.get("id") is not None:
            by_id_int[int(res["id"])] = res

    still_failed_ids: list[int] = []
    if failed_ids:
        retry_results = await asyncio.gather(
            *(_one(hid) for hid in failed_ids),
            return_exceptions=True,
        )
        for hid, res in zip(failed_ids, retry_results, strict=True):
            if isinstance(res, BaseException):
                if not isinstance(res, Exception):
                    raise res
                logger.warning(
                    "Valve herodata retry failed for hero_id=%d (%s)",
                    hid,
                    res,
                )
                still_failed_ids.append(hid)
            elif res is not None and res.get("id") is not None:
                by_id_int[int(res["id"])] = res

    fresh_count = len(by_id_int)
    backfilled = 0
    unresolved_ids: list[int] = []
    for hid in still_failed_ids:
        cached_entry = existing_cache.get(str(hid))
        if isinstance(cached_entry, dict) and cached_entry.get("id") is not None:
            by_id_int[int(cached_entry["id"])] = cached_entry
            backfilled += 1
        else:
            unresolved_ids.append(hid)
    if backfilled:
        logger.warning(
            "Backfilled %d failed Valve herodata entries from cached herodata_by_id.json",
            backfilled,
        )

    if (
        hero_ids
        and len(unresolved_ids) >= _MIN_PARTIAL_MISSING_COUNT
        and (len(unresolved_ids) / len(hero_ids)) > _MAX_PARTIAL_MISSING_RATIO
    ):
        raise ValveDatafeedTransientError(
            f"Valve herodata missing {len(unresolved_ids)}/{len(hero_ids)} heroes after retry and cache backfill"
        )
    if not by_id_int:
        raise ValueError("Valve herodata returned zero hero records")

    if fresh_count > 0:
        _write_cache_json(
            cache_subdir,
            "herodata_by_id.json",
            {str(k): v for k, v in sorted(by_id_int.items())},
        )
    return [by_id_int[k] for k in sorted(by_id_int)]


async def _fetch_item_list(
    client: httpx.AsyncClient,
    cache_subdir: Path | None,
    base_url: str,
) -> list[dict[str, Any]]:
    try:
        payload = await _get_datafeed_json(
            client, "itemlist", params={"language": "english"}, base_url=base_url
        )
        items = _extract_result_data(payload, "itemlist").get("itemabilities")
        if not isinstance(items, list):
            raise ValueError("Valve itemlist response missing 'result.data.itemabilities'")
        clean = [it for it in items if isinstance(it, dict) and it.get("id") is not None]
        _write_cache_json(cache_subdir, "itemlist.json", clean)
        return clean
    except DATAFEED_FETCH_ERRORS as exc:
        cached = _read_cache_json(cache_subdir, "itemlist.json")
        if isinstance(cached, list):
            logger.warning("Failed to fetch Valve itemlist (%s); using cache", exc)
            return cached
        raise


async def _fetch_all_itemdata(
    client: httpx.AsyncClient,
    item_list: list[dict[str, Any]],
    cache_subdir: Path | None,
    base_url: str,
    max_concurrency: int,
    *,
    sem: asyncio.Semaphore | None = None,
) -> dict[int, dict[str, Any]]:
    candidates = [
        it
        for it in item_list
        if not str(it.get("name") or "").startswith("item_recipe_")
        and int(it.get("neutral_item_tier", -1)) == -1
    ]
    gate = sem if sem is not None else asyncio.Semaphore(max(1, int(max_concurrency)))

    async def _one(item_id: int) -> dict[str, Any] | None:
        async with gate:
            payload = await _get_datafeed_json(
                client,
                "itemdata",
                params={"language": "english", "item_id": int(item_id)},
                base_url=base_url,
            )
            items = _extract_result_data(payload, "itemdata").get("items")
            if items is not None and not isinstance(items, list):
                raise ValueError(
                    f"Valve itemdata 'items' must be a list, got {type(items).__name__}"
                )
            return items[0] if items and isinstance(items[0], dict) else None

    item_ids = [int(it["id"]) for it in candidates]
    existing_cache = _read_cache_dict_safe(cache_subdir, "itemdata_by_id.json")

    raw_results = await asyncio.gather(
        *(_one(iid) for iid in item_ids),
        return_exceptions=True,
    )
    by_id_int: dict[int, dict[str, Any]] = {}
    failed_ids: list[int] = []
    for iid, res in zip(item_ids, raw_results, strict=True):
        if isinstance(res, BaseException):
            if not isinstance(res, Exception):
                raise res
            logger.warning(
                "Valve itemdata fetch failed for item_id=%d (%s); retrying once",
                iid,
                res,
            )
            failed_ids.append(iid)
        elif res is not None and res.get("id") is not None:
            by_id_int[int(res["id"])] = res

    still_failed_ids: list[int] = []
    if failed_ids:
        retry_results = await asyncio.gather(
            *(_one(iid) for iid in failed_ids),
            return_exceptions=True,
        )
        for iid, res in zip(failed_ids, retry_results, strict=True):
            if isinstance(res, BaseException):
                if not isinstance(res, Exception):
                    raise res
                logger.warning(
                    "Valve itemdata retry failed for item_id=%d (%s)",
                    iid,
                    res,
                )
                still_failed_ids.append(iid)
            elif res is not None and res.get("id") is not None:
                by_id_int[int(res["id"])] = res

    fresh_count = len(by_id_int)
    backfilled = 0
    unresolved_ids: list[int] = []
    for iid in still_failed_ids:
        cached_entry = existing_cache.get(str(iid))
        if isinstance(cached_entry, dict) and cached_entry.get("id") is not None:
            by_id_int[int(cached_entry["id"])] = cached_entry
            backfilled += 1
        else:
            unresolved_ids.append(iid)
    if backfilled:
        logger.warning(
            "Backfilled %d failed Valve itemdata entries from cached itemdata_by_id.json",
            backfilled,
        )

    if (
        item_ids
        and len(unresolved_ids) >= _MIN_PARTIAL_MISSING_COUNT
        and (len(unresolved_ids) / len(item_ids)) > _MAX_PARTIAL_MISSING_RATIO
    ):
        raise ValveDatafeedTransientError(
            f"Valve itemdata missing {len(unresolved_ids)}/{len(item_ids)} items after retry and cache backfill"
        )
    if candidates and not by_id_int:
        raise ValueError("Valve itemdata returned zero item records")

    if fresh_count > 0:
        _write_cache_json(
            cache_subdir,
            "itemdata_by_id.json",
            {str(k): v for k, v in sorted(by_id_int.items())},
        )
    return by_id_int


async def _fetch_ability_list(
    client: httpx.AsyncClient,
    cache_subdir: Path | None,
    base_url: str,
) -> list[dict[str, Any]]:
    try:
        payload = await _get_datafeed_json(
            client, "abilitylist", params={"language": "english"}, base_url=base_url
        )
        abilities = _extract_result_data(payload, "abilitylist").get("itemabilities")
        if not isinstance(abilities, list):
            raise ValueError("Valve abilitylist response missing 'result.data.itemabilities'")
        clean = [ab for ab in abilities if isinstance(ab, dict) and ab.get("id") is not None]
        _write_cache_json(cache_subdir, "abilitylist.json", clean)
        return clean
    except DATAFEED_FETCH_ERRORS as exc:
        cached = _read_cache_json(cache_subdir, "abilitylist.json")
        if isinstance(cached, list):
            logger.warning("Failed to fetch Valve abilitylist (%s); using cache", exc)
            return cached
        raise


async def fetch_valve_constants(
    client: httpx.AsyncClient,
    *,
    patch_name: str | None = None,
    cache_dir: Path | None = None,
    base_url: str = DOTA2_DATAFEED_BASE_URL,
    max_concurrency: int = 12,
) -> dict[str, Any]:
    """Fetch complete Valve datafeed heroes, items, abilities, and optional patch item IDs."""
    cache_subdir = cache_dir / "valve_datafeed" if cache_dir is not None else None

    hero_list, item_list, ability_list = await asyncio.gather(
        _fetch_hero_list(client, cache_subdir, base_url),
        _fetch_item_list(client, cache_subdir, base_url),
        _fetch_ability_list(client, cache_subdir, base_url),
    )

    shared_sem = asyncio.Semaphore(max(1, int(max_concurrency)))
    heroes, itemdata = await asyncio.gather(
        _fetch_all_herodata(
            client, hero_list, cache_subdir, base_url, max_concurrency, sem=shared_sem
        ),
        _fetch_all_itemdata(
            client, item_list, cache_subdir, base_url, max_concurrency, sem=shared_sem
        ),
    )

    patch_item_ids: list[int] = []
    if patch_name:
        try:
            pn = await fetch_valve_patchnotes(
                client, patch_name, cache_dir=cache_dir, base_url=base_url
            )
            seen_pids: set[int] = set()
            pn_items = pn.get("items")
            if pn_items is not None and not isinstance(pn_items, list):
                raise ValueError(
                    f"Valve patchnotes 'items' must be a list, got {type(pn_items).__name__}"
                )
            for entry in pn_items or []:
                if isinstance(entry, dict) and entry.get("ability_id") is not None:
                    pid = int(entry["ability_id"])
                    if pid not in seen_pids:
                        seen_pids.add(pid)
                        patch_item_ids.append(pid)
        except DATAFEED_FETCH_ERRORS as exc:
            logger.warning(
                "Could not fetch Valve patchnotes for %s (%s); continuing without patch_item_ids",
                patch_name,
                exc,
            )

    return {
        "heroes": heroes,
        "itemlist": item_list,
        "itemdata": itemdata,
        "abilitylist": ability_list,
        "patch_item_ids": patch_item_ids,
    }
