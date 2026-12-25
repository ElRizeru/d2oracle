"""Hugging Face Datasets storage client for shards, vocab.json, and latest.json."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import (
    EntryNotFoundError,
    HfHubHTTPError,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
)
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from shared.constants import PARQUET_SCHEMA_VERSION, VOCAB_SCHEMA_VERSION

logger = logging.getLogger(__name__)


class HFStorageError(RuntimeError):
    """Recognized Hugging Face Hub storage or remote manifest failure."""


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return chain


def _unwrap_hf_runtime_error(exc: RuntimeError) -> BaseException | None:
    """Extract a recognized transport/Hub error wrapped by huggingface_hub LFS RuntimeError."""
    for cause in _iter_exception_chain(exc)[1:]:
        if isinstance(cause, (HfHubHTTPError, httpx.HTTPError, OSError)):
            return cause
    return None


def is_hf_auth_error(exc: BaseException) -> bool:
    """Return True for non-retryable Hugging Face HTTP 401/403 authentication errors."""
    for cur in _iter_exception_chain(exc):
        if isinstance(cur, HfHubHTTPError):
            resp = getattr(cur, "response", None)
            if getattr(resp, "status_code", None) in (401, 403):
                return True
        msg = str(cur)
        if any(
            tok in msg
            for tok in (
                "401 Client Error",
                "403 Client Error",
                "HTTP 401",
                "HTTP 403",
                "401 Unauthorized",
                "403 Forbidden",
            )
        ):
            return True
    return False


def _is_retryable_hf_error(exc: BaseException) -> bool:
    if is_hf_auth_error(exc):
        return False
    if isinstance(exc, (ValueError, TypeError, HFStorageError)):
        return False
    for cur in _iter_exception_chain(exc):
        if isinstance(cur, HfHubHTTPError):
            resp = getattr(cur, "response", None)
            status = getattr(resp, "status_code", None)
            if isinstance(status, int) and 400 <= status < 500 and status not in (408, 429):
                return False
    return True


def sanitize_patch_name(name: str) -> str:
    """Normalize a patch name for safe directory paths (e.g., '7.41f' -> '7.41f')."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned.strip("_") or "unknown"


def patch_data_prefix(gv_id: int, gv_name: str) -> str:
    return f"data/gv_{int(gv_id)}_{sanitize_patch_name(gv_name)}"


class HFDatasetStorage:
    """Uploads Parquet shards, vocab.json, and latest.json to Hugging Face Datasets."""

    def __init__(self, repo_id: str, token: str) -> None:
        self.repo_id = repo_id
        self._api = HfApi(token=token)

    @retry(
        retry=retry_if_exception(_is_retryable_hf_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1.0, max=10.0),
        reraise=True,
    )
    def _ensure_repo_sync(self) -> None:
        self._api.create_repo(
            repo_id=self.repo_id,
            repo_type="dataset",
            exist_ok=True,
        )

    async def ensure_repo(self) -> None:
        await asyncio.to_thread(self._ensure_repo_sync)

    @retry(
        retry=retry_if_exception(_is_retryable_hf_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1.0, max=10.0),
        reraise=True,
    )
    def _upload_file_sync(self, local_path: Path, path_in_repo: str, commit_message: str) -> str:
        try:
            return self._api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=path_in_repo,
                repo_id=self.repo_id,
                repo_type="dataset",
                commit_message=commit_message,
            )
        except RuntimeError as exc:
            cause = _unwrap_hf_runtime_error(exc)
            if cause is not None:
                raise cause from exc
            raise

    @retry(
        retry=retry_if_exception(_is_retryable_hf_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1.0, max=10.0),
        reraise=True,
    )
    def _create_commit_sync(self, operations: list[CommitOperationAdd], commit_message: str) -> Any:
        try:
            return self._api.create_commit(
                repo_id=self.repo_id,
                repo_type="dataset",
                operations=operations,
                commit_message=commit_message,
            )
        except RuntimeError as exc:
            cause = _unwrap_hf_runtime_error(exc)
            if cause is not None:
                raise cause from exc
            raise

    @retry(
        retry=retry_if_exception(_is_retryable_hf_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1.0, max=10.0),
        reraise=True,
    )
    def _read_latest_manifest_sync(self) -> dict[str, Any] | None:
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                downloaded = self._api.hf_hub_download(
                    repo_id=self.repo_id,
                    filename="latest.json",
                    repo_type="dataset",
                    local_dir=tmpdir,
                    force_download=True,
                )
                raw = Path(downloaded).read_text(encoding="utf-8")
        except (EntryNotFoundError, RemoteEntryNotFoundError, RepositoryNotFoundError):
            return None
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise HFStorageError(f"Invalid JSON in remote latest.json: {exc}") from exc
        if not isinstance(parsed, dict):
            raise HFStorageError(
                f"Expected JSON object in remote latest.json, got {type(parsed).__name__}"
            )
        return parsed

    async def read_latest_manifest(self) -> dict[str, Any] | None:
        return await asyncio.to_thread(self._read_latest_manifest_sync)

    @retry(
        retry=retry_if_exception(_is_retryable_hf_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1.0, max=10.0),
        reraise=True,
    )
    def _download_file_sync(self, path_in_repo: str, local_dir: Path) -> Path:
        local_dir.mkdir(parents=True, exist_ok=True)
        downloaded = self._api.hf_hub_download(
            repo_id=self.repo_id,
            filename=path_in_repo,
            repo_type="dataset",
            local_dir=str(local_dir),
            force_download=True,
        )
        return Path(downloaded)

    async def download_file(self, path_in_repo: str, local_dir: Path) -> Path:
        return await asyncio.to_thread(self._download_file_sync, path_in_repo, local_dir)

    async def _commit_shard_and_manifest(
        self,
        *,
        gv_id: int,
        gv_name: str,
        as_of_datetime: int,
        existing: dict[str, Any] | None,
        path_in_repo: str,
        shard_path: Path,
        shards: list[dict[str, Any]],
        commit_message: str,
    ) -> dict[str, Any]:
        prefix = patch_data_prefix(gv_id, gv_name)
        vocab_path = (
            existing.get("vocab_path")
            if existing and int(existing.get("game_version_id") or -1) == int(gv_id)
            else f"{prefix}/vocab.json"
        )
        manifest = self._build_manifest(
            gv_id=gv_id,
            gv_name=gv_name,
            as_of_datetime=as_of_datetime,
            vocab_path=str(vocab_path),
            shards=shards,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            local_manifest = Path(tmpdir) / "latest.json"
            local_manifest.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            operations = [
                CommitOperationAdd(
                    path_in_repo=path_in_repo,
                    path_or_fileobj=str(shard_path),
                ),
                CommitOperationAdd(
                    path_in_repo="latest.json",
                    path_or_fileobj=str(local_manifest),
                ),
            ]
            await asyncio.to_thread(self._create_commit_sync, operations, commit_message)
        return manifest

    async def replace_shard_and_update_manifest(
        self,
        *,
        gv_id: int,
        gv_name: str,
        as_of_datetime: int,
        path_in_repo: str,
        shard_path: Path,
        shard_meta: dict[str, Any],
        commit_message: str,
    ) -> dict[str, Any]:
        """Atomically overwrite an existing Parquet shard on HF and refresh its manifest entry."""
        existing = await self.read_latest_manifest()
        existing_shards = self._compatible_existing_shards(existing, gv_id)
        updated_shards: list[dict[str, Any]] = []
        replaced = False
        for entry in existing_shards:
            if entry.get("path") == path_in_repo:
                updated_shards.append({**entry, **shard_meta, "path": path_in_repo})
                replaced = True
            else:
                updated_shards.append(entry)
        if not replaced:
            raise ValueError(
                f"Shard {path_in_repo!r} not found in compatible manifest for gv={gv_id}"
            )

        manifest = await self._commit_shard_and_manifest(
            gv_id=gv_id,
            gv_name=gv_name,
            as_of_datetime=as_of_datetime,
            existing=existing,
            path_in_repo=path_in_repo,
            shard_path=shard_path,
            shards=updated_shards,
            commit_message=commit_message,
        )
        logger.info("Replaced repaired shard %s (%d rows)", path_in_repo, shard_meta["num_rows"])
        return manifest

    async def upload_vocab(self, gv_id: int, gv_name: str, vocab: dict[str, Any]) -> str:
        prefix = patch_data_prefix(gv_id, gv_name)
        path_in_repo = f"{prefix}/vocab.json"
        with tempfile.TemporaryDirectory() as tmpdir:
            local_vocab = Path(tmpdir) / "vocab.json"
            local_vocab.write_text(
                json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            await asyncio.to_thread(
                self._upload_file_sync,
                local_vocab,
                path_in_repo,
                f"Update vocab.json for patch {gv_name} (gv={gv_id})",
            )
        logger.info("Uploaded %s to HF dataset %s", path_in_repo, self.repo_id)
        return path_in_repo

    async def _write_and_upload_manifest(
        self, manifest: dict[str, Any], commit_message: str
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            local_manifest = Path(tmpdir) / "latest.json"
            local_manifest.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            await asyncio.to_thread(
                self._upload_file_sync,
                local_manifest,
                "latest.json",
                commit_message,
            )

    @staticmethod
    def _compatible_existing_shards(
        existing: dict[str, Any] | None, gv_id: int
    ) -> list[dict[str, Any]]:
        if not existing or int(existing.get("game_version_id") or -1) != int(gv_id):
            return []
        shards = list(existing.get("shards") or [])
        existing_schema = int(
            existing.get("parquet_schema_version") or existing.get("schema_version") or 1
        )
        if existing_schema != PARQUET_SCHEMA_VERSION:
            if shards:
                logger.warning(
                    "Dropping %d existing shards for gv=%d due to parquet_schema_version %d != %d",
                    len(shards),
                    gv_id,
                    existing_schema,
                    PARQUET_SCHEMA_VERSION,
                )
            return []
        existing_vocab_schema = int(existing.get("vocab_schema_version") or 1)
        if existing_vocab_schema != VOCAB_SCHEMA_VERSION:
            if shards:
                logger.warning(
                    "Dropping %d existing shards for gv=%d due to vocab_schema_version %d != %d",
                    len(shards),
                    gv_id,
                    existing_vocab_schema,
                    VOCAB_SCHEMA_VERSION,
                )
            return []
        return shards

    @staticmethod
    def _build_manifest(
        *,
        gv_id: int,
        gv_name: str,
        as_of_datetime: int,
        vocab_path: str,
        shards: list[dict[str, Any]],
    ) -> dict[str, Any]:
        prefix = patch_data_prefix(gv_id, gv_name)
        return {
            "schema_version": PARQUET_SCHEMA_VERSION,
            "parquet_schema_version": PARQUET_SCHEMA_VERSION,
            "vocab_schema_version": VOCAB_SCHEMA_VERSION,
            "game_version_id": int(gv_id),
            "game_version_name": str(gv_name),
            "as_of_datetime": int(as_of_datetime),
            "updated_at": datetime.now(UTC).isoformat(),
            "data_prefix": f"{prefix}/",
            "vocab_path": vocab_path,
            "shards": shards,
            "total_matches": sum(int(s.get("num_rows") or 0) for s in shards),
        }

    async def update_manifest_for_patch(
        self,
        gv_id: int,
        gv_name: str,
        as_of_datetime: int,
        vocab_path: str,
    ) -> dict[str, Any]:
        """Update root latest.json when initializing or switching to a patch."""
        existing = await self.read_latest_manifest()
        shards = self._compatible_existing_shards(existing, gv_id)
        manifest = self._build_manifest(
            gv_id=gv_id,
            gv_name=gv_name,
            as_of_datetime=as_of_datetime,
            vocab_path=vocab_path,
            shards=shards,
        )
        await self._write_and_upload_manifest(
            manifest, f"Switch latest.json to patch {gv_name} (gv={gv_id})"
        )
        logger.info("Updated latest.json on HF for patch %s (gv=%s)", gv_name, gv_id)
        return manifest

    async def upload_shard_and_update_manifest(
        self,
        *,
        gv_id: int,
        gv_name: str,
        as_of_datetime: int,
        shard_path: Path,
        shard_meta: dict[str, Any],
        is_active_patch: bool = True,
    ) -> dict[str, Any] | None:
        """Upload a Parquet shard under data/gv_<id>_<name>/ and atomically update latest.json if active."""
        prefix = patch_data_prefix(gv_id, gv_name)
        path_in_repo = f"{prefix}/{shard_path.name}"

        if not is_active_patch:
            await asyncio.to_thread(
                self._upload_file_sync,
                shard_path,
                path_in_repo,
                f"Upload {shard_meta['num_rows']} matches for patch {gv_name} (gv={gv_id})",
            )
            logger.info("Uploaded shard %s (%d rows)", path_in_repo, shard_meta["num_rows"])
            return None

        existing = await self.read_latest_manifest()
        shards = [
            s
            for s in self._compatible_existing_shards(existing, gv_id)
            if s.get("path") != path_in_repo
        ]
        shards.append({**shard_meta, "path": path_in_repo})

        commit_message = (
            f"Upload {shard_meta['num_rows']} matches ({shard_path.name}) "
            f"and update latest.json for patch {gv_name} (gv={gv_id})"
        )
        manifest = await self._commit_shard_and_manifest(
            gv_id=gv_id,
            gv_name=gv_name,
            as_of_datetime=as_of_datetime,
            existing=existing,
            path_in_repo=path_in_repo,
            shard_path=shard_path,
            shards=shards,
            commit_message=commit_message,
        )
        logger.info(
            "Uploaded shard %s (%d rows) and updated latest.json atomically",
            path_in_repo,
            shard_meta["num_rows"],
        )
        return manifest
