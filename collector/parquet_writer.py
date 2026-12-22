"""Write validated match batches to zstd-compressed Parquet shards."""

from __future__ import annotations

import gc
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from shared.constants import PARQUET_ARROW_SCHEMA

DEFAULT_PARQUET_CHUNK_SIZE: int = 500


def write_parquet_shard(
    records: Iterable[dict[str, Any]],
    output_dir: Path,
    *,
    timestamp: int | None = None,
    chunk_size: int = DEFAULT_PARQUET_CHUNK_SIZE,
) -> tuple[Path, dict[str, Any]]:
    """Stream validated match records into a zstd-compressed Parquet file in bounded RAM chunks."""
    output_dir.mkdir(parents=True, exist_ok=True)
    step = max(1, int(chunk_size))
    tmp_path = output_dir / f".tmp_matches_{time.monotonic_ns()}.parquet"

    n = 0
    min_match_id: int | None = None
    max_match_id: int | None = None
    min_start: int | None = None
    max_start: int | None = None
    chunk: list[dict[str, Any]] = []
    writer: pq.ParquetWriter | None = None

    def _flush_chunk(rows: list[dict[str, Any]]) -> None:
        nonlocal writer
        if not rows:
            return
        if writer is None:
            writer = pq.ParquetWriter(tmp_path, PARQUET_ARROW_SCHEMA, compression="zstd")
        table = pa.Table.from_pylist(rows, schema=PARQUET_ARROW_SCHEMA)
        try:
            writer.write_table(table)
        finally:
            del table

    try:
        for r in records:
            n += 1
            raw_mid = r.get("match_id")
            if raw_mid is not None:
                mid = int(raw_mid)
                min_match_id = mid if min_match_id is None else min(min_match_id, mid)
                max_match_id = mid if max_match_id is None else max(max_match_id, mid)
            st = int(r["start_datetime"])
            min_start = st if min_start is None else min(min_start, st)
            max_start = st if max_start is None else max(max_start, st)
            chunk.append(r)
            if len(chunk) >= step:
                _flush_chunk(chunk)
                chunk.clear()
                pa.default_memory_pool().release_unused()

        if chunk:
            _flush_chunk(chunk)
            chunk.clear()

        if n == 0 or writer is None:
            raise ValueError("Cannot write an empty Parquet shard")

        writer.close()
        writer = None

        if min_match_id is not None and max_match_id is not None:
            shard_path = output_dir / f"matches_{min_match_id}_{max_match_id}_{n}.parquet"
        else:
            ts = int(timestamp if timestamp is not None else time.time())
            shard_path = output_dir / f"matches_{ts}_{n}.parquet"
            if shard_path.exists():
                shard_path = output_dir / f"matches_{ts}_{n}_{time.monotonic_ns() % 100000}.parquet"
        tmp_path.replace(shard_path)
    except BaseException:
        if writer is not None:
            writer.close()
            writer = None
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    finally:
        if writer is not None:
            writer.close()
        chunk.clear()
        pa.default_memory_pool().release_unused()
        gc.collect()

    meta: dict[str, Any] = {
        "num_rows": n,
        "min_start_datetime": int(min_start or 0),
        "max_start_datetime": int(max_start or 0),
        "size_bytes": shard_path.stat().st_size,
        "created_at": datetime.now(UTC).isoformat(),
    }
    return shard_path, meta
