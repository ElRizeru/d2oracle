"""CLI argument parsing and client wiring for the d2oracle match collector."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import signal
import sys

import httpx

from collector.clients.hf_storage import HFDatasetStorage
from collector.clients.opendota import OpenDotaClient
from collector.clients.steam import SteamClient
from collector.clients.stratz import StratzClient
from collector.config import CollectorSettings
from collector.db import CollectorDB
from collector.discovery import DiscoveryEngine
from collector.patch_manager import PatchManager
from collector.rate_limit import (
    build_opendota_rate_limiter,
    build_steam_rate_limiter,
    build_stratz_rate_limiter,
)

logger = logging.getLogger("d2oracle.collector")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="d2oracle-collector",
        description="Collect Dota 2 Immortal & Pro matches for d2oracle.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Collect a small real batch (default --limit 20), pack Parquet, and upload to HF.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after collecting N valid matches (defaults to 20 under --dry-run).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Execute a single discovery + collection pass and exit.",
    )
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help="Skip uploading buffered shards to Hugging Face (useful for local debugging).",
    )
    return parser


async def _run_from_args(args: argparse.Namespace) -> int:
    # Local import avoids circular dependency because collector.main re-exports cli.
    from collector.main import CollectorRunner

    settings = CollectorSettings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    limit = args.limit
    if args.dry_run and limit is None:
        limit = 20

    stop_event = asyncio.Event()
    db = CollectorDB(settings.sqlite_path)
    has_od_key = settings.opendota_api_key is not None
    od_rl = build_opendota_rate_limiter(
        rpm=settings.opendota_rpm_limit,
        rpd=settings.opendota_rpd_limit,
        has_api_key=has_od_key,
        stop_event=stop_event,
    )

    async with httpx.AsyncClient(timeout=30.0) as http_client:
        stratz: StratzClient | None = None
        if settings.collector_backend == "hybrid":
            assert settings.stratz_token is not None
            stratz_rl = build_stratz_rate_limiter(
                rps=settings.stratz_rps_limit,
                rpm=settings.stratz_rpm_limit,
                rph=settings.stratz_rph_limit,
                rpd=settings.stratz_rpd_limit,
                stop_event=stop_event,
            )
            stratz = StratzClient(
                token=settings.stratz_token.get_secret_value(),
                rate_limiter=stratz_rl,
                http_client=http_client,
            )
        opendota = OpenDotaClient(
            rate_limiter=od_rl,
            http_client=http_client,
            api_key=settings.opendota_api_key.get_secret_value() if has_od_key else None,
        )
        steam: SteamClient | None = None
        if settings.steam_api_key is not None:
            steam_rl = build_steam_rate_limiter(
                rps=settings.steam_rps_limit,
                rpm=settings.steam_rpm_limit,
                rpd=settings.steam_rpd_limit,
                stop_event=stop_event,
            )
            steam = SteamClient(
                api_key=settings.steam_api_key.get_secret_value(),
                rate_limiter=steam_rl,
                http_client=http_client,
            )
        else:
            logger.warning(
                "STEAM_API_KEY is not set; running without Steam enrichment, live seeds, or match history discovery"
            )

        hf_storage = HFDatasetStorage(
            repo_id=settings.hf_repo_id,
            token=settings.hf_token.get_secret_value(),
        )
        patch_manager = PatchManager(
            target_game_version=settings.target_game_version,
            db=db,
            stratz=stratz,
            hf_storage=hf_storage,
            http_client=http_client,
            constants_cache_dir=settings.constants_cache_dir,
            parquet_dir=settings.parquet_dir,
            flush_batch_size=settings.batch_size,
        )
        discovery = DiscoveryEngine(
            db=db,
            stratz=stratz,
            opendota=opendota,
            steam=steam,
            public_min_delay_seconds=settings.public_match_min_delay_seconds,
            public_max_delay_seconds=settings.public_match_max_delay_seconds,
            pro_min_delay_seconds=settings.pro_match_min_delay_seconds,
            bfs_batch_size=settings.player_bfs_batch_size,
            bfs_cooldown_seconds=settings.player_bfs_cooldown_seconds,
            bfs_max_age_seconds=settings.player_bfs_max_age_seconds,
        )
        runner = CollectorRunner(
            settings=settings,
            db=db,
            stratz=stratz,
            opendota=opendota,
            hf_storage=hf_storage,
            patch_manager=patch_manager,
            discovery=discovery,
            steam=steam,
            stop_event=stop_event,
        )

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, runner.request_stop)

        try:
            summary = await runner.run(
                limit=limit,
                dry_run=args.dry_run,
                once=args.once,
                no_upload=args.no_upload,
            )
            logger.info(
                "Finished run: patch=%s(gv=%d) collected=%d rejected=%d retried=%d flushed_shards=%d stats=%s",
                summary.gv_name,
                summary.gv_id,
                summary.collected,
                summary.rejected,
                summary.retried,
                summary.flushed_shards,
                summary.stats,
            )
        finally:
            db.close()

    return 0


def cli(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return asyncio.run(_run_from_args(args))


if __name__ == "__main__":
    sys.exit(cli())
