"""Async OpenDota REST API client with header-aware rate limiting."""

from __future__ import annotations

import logging
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from collector.rate_limit import MultiWindowRateLimiter
from shared.constants import IMMORTAL_BRACKET, MIN_DURATION_SECONDS, OPENDOTA_API_URL

logger = logging.getLogger(__name__)


class OpenDotaTransientError(RuntimeError):
    """Retryable OpenDota REST error (429, 5xx, transport)."""


class OpenDotaClient:
    """Async client for OpenDota REST API endpoints used in match discovery and ingestion."""

    def __init__(
        self,
        rate_limiter: MultiWindowRateLimiter,
        http_client: httpx.AsyncClient | None = None,
        base_url: str = OPENDOTA_API_URL,
        api_key: str | None = None,
    ) -> None:
        self.rate_limiter = rate_limiter
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key.strip() if api_key and api_key.strip() else None
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=25.0)

    def _redact(self, text: str) -> str:
        if self._api_key and self._api_key in text:
            return text.replace(self._api_key, "[REDACTED]")
        return text

    def _redacted_request(self, request: httpx.Request) -> httpx.Request:
        if self._api_key is None or "api_key" not in request.url.params:
            return request
        return httpx.Request(request.method, request.url.copy_remove_param("api_key"))

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        req_params: dict[str, Any] = dict(params or {})
        if self._api_key is not None:
            req_params["api_key"] = self._api_key
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(OpenDotaTransientError),
            stop=stop_after_attempt(4),
            wait=wait_exponential_jitter(initial=1.0, max=15.0),
            reraise=True,
        ):
            with attempt:
                await self.rate_limiter.acquire()
                try:
                    resp = await self._client.get(url, params=req_params or None, timeout=25.0)
                except httpx.HTTPError as exc:
                    raise OpenDotaTransientError(
                        self._redact(f"OpenDota request error on {path}: {exc}")
                    ) from None
                await self.rate_limiter.update_from_headers(resp.headers)

                if resp.status_code == 429:
                    wait = await self.rate_limiter.notify_rate_limited(resp.headers)
                    logger.warning("OpenDota returned 429; cooling down %.1fs", wait)
                    raise OpenDotaTransientError("OpenDota HTTP 429")
                if resp.status_code >= 500:
                    raise OpenDotaTransientError(f"OpenDota HTTP {resp.status_code}")
                if resp.status_code == 404:
                    return None
                if resp.status_code >= 400:
                    redacted_req = self._redacted_request(resp.request)
                    redacted_resp = httpx.Response(
                        status_code=resp.status_code,
                        headers=resp.headers,
                        content=self._redact(resp.text).encode("utf-8"),
                        request=redacted_req,
                    )
                    raise httpx.HTTPStatusError(
                        f"OpenDota HTTP {resp.status_code} on {path}",
                        request=redacted_req,
                        response=redacted_resp,
                    )
                try:
                    return resp.json()
                except ValueError as exc:
                    raise OpenDotaTransientError(
                        f"OpenDota invalid JSON response on {path}: {exc}"
                    ) from None

        raise AssertionError("Unreachable retry termination")

    async def get_public_matches(
        self,
        *,
        min_rank: int = IMMORTAL_BRACKET * 10,
        less_than_match_id: int | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"min_rank": int(min_rank)}
        if less_than_match_id is not None:
            params["less_than_match_id"] = int(less_than_match_id)
        data = await self._get_json("publicMatches", params=params)
        return list(data) if isinstance(data, list) else []

    async def get_pro_matches(
        self, *, less_than_match_id: int | None = None
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if less_than_match_id is not None:
            params["less_than_match_id"] = int(less_than_match_id)
        data = await self._get_json("proMatches", params=params or None)
        return list(data) if isinstance(data, list) else []

    async def get_live_games(self) -> list[dict[str, Any]]:
        """Fetch top live watch-tab and pro league games from OpenDota /live."""
        data = await self._get_json("live")
        return list(data) if isinstance(data, list) else []

    async def get_explorer_league_matches(
        self, since_start_time: int, *, limit: int = 200
    ) -> list[dict[str, Any]]:
        """Query OpenDota SQL Explorer for recent league Captains Mode matches."""
        since_int = max(0, int(since_start_time))
        lim = max(1, min(500, int(limit)))
        sql = (
            "SELECT match_id, start_time, duration, leagueid "
            "FROM matches "
            f"WHERE leagueid > 0 AND game_mode = 2 AND duration >= {MIN_DURATION_SECONDS} AND start_time >= {since_int} "
            f"ORDER BY match_id DESC LIMIT {lim}"
        )
        data = await self._get_json("explorer", params={"sql": sql})
        if isinstance(data, dict) and isinstance(data.get("rows"), list):
            return list(data["rows"])
        return []

    async def get_match(self, match_id: int) -> dict[str, Any] | None:
        """Fetch parsed match details from OpenDota (used on demand for new-patch item purchases)."""
        data = await self._get_json(f"matches/{int(match_id)}")
        return dict(data) if isinstance(data, dict) else None
