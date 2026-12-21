"""Application settings for the d2oracle match collector."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class CollectorSettings(BaseSettings):
    """Configuration loaded from environment variables and local .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    collector_backend: Literal["hybrid", "opendota"] = "hybrid"
    stratz_token: SecretStr | None = None
    opendota_api_key: SecretStr | None = None
    hf_token: SecretStr
    steam_api_key: SecretStr | None = None
    hf_repo_id: str = "rizeru/d2oracle-data"
    enable_shard_repair: bool = True

    target_game_version: str = "auto"

    batch_size: int = Field(default=5000, ge=1)
    sqlite_path: Path = Path("data/d2oracle.sqlite3")
    parquet_dir: Path = Path("data/shards")
    constants_cache_dir: Path = Path("data/constants")

    patch_check_interval_seconds: int = Field(default=3600, ge=60)
    pro_discovery_interval_seconds: int = Field(default=1800, ge=60)
    public_discovery_interval_seconds: int = Field(default=1800, ge=60)
    steam_live_discovery_interval_seconds: int = Field(default=600, ge=60)

    # Safe STRATZ rate ceilings (used only when collector_backend="hybrid")
    stratz_rps_limit: int = Field(default=6, ge=1, le=8)
    stratz_rpm_limit: int = Field(default=130, ge=1, le=150)
    stratz_rph_limit: int = Field(default=1350, ge=1, le=1500)
    stratz_rpd_limit: int = Field(default=14000, ge=1, le=15000)

    # Safe OpenDota rate ceilings (free tier: 60/m, 3000/d; higher with OPENDOTA_API_KEY)
    opendota_rpm_limit: int = Field(default=50, ge=1, le=1200)
    opendota_rpd_limit: int = Field(default=2850, ge=1, le=1_000_000)

    # Safe Steam Web API rate ceilings (100,000/day hard limit)
    steam_rps_limit: int = Field(default=5, ge=1, le=20)
    steam_rpm_limit: int = Field(default=240, ge=1, le=600)
    steam_rpd_limit: int = Field(default=90000, ge=1, le=100000)
    steam_match_concurrency: int = Field(default=4, ge=1, le=10)

    # Discovery lag windows so STRATZ/OpenDota have time to parse matches
    public_match_min_delay_seconds: int = Field(default=3600, ge=0)
    public_match_max_delay_seconds: int = Field(default=10800, ge=60)
    pro_match_min_delay_seconds: int = Field(default=1800, ge=0)

    player_bfs_batch_size: int = Field(default=10, ge=1, le=10)
    player_bfs_cooldown_seconds: int = Field(default=14400, ge=0)
    player_bfs_max_age_seconds: int = Field(
        default=0,
        ge=0,
        description="Max age of matches to discover via BFS in seconds; 0 means entire active patch from as_of_datetime.",
    )
    match_retry_cooldown_seconds: int = Field(default=1800, ge=0, le=86400)

    log_level: str = "INFO"

    @field_validator("steam_api_key", "stratz_token", "opendota_api_key", mode="before")
    @classmethod
    def normalize_blank_secret(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @model_validator(mode="after")
    def validate_backend_and_limits(self) -> CollectorSettings:
        if self.collector_backend == "hybrid" and self.stratz_token is None:
            raise ValueError("STRATZ_TOKEN is required when COLLECTOR_BACKEND=hybrid")
        if self.opendota_api_key is None:
            if self.opendota_rpm_limit > 60:
                raise ValueError(
                    "OPENDOTA_RPM_LIMIT cannot exceed 60 without an official OPENDOTA_API_KEY"
                )
            if self.opendota_rpd_limit > 3000:
                raise ValueError(
                    "OPENDOTA_RPD_LIMIT cannot exceed 3000 without an official OPENDOTA_API_KEY"
                )
        return self

    @field_validator("target_game_version")
    @classmethod
    def validate_target_game_version(cls, v: str) -> str:
        clean = v.strip()
        if clean.lower() == "auto":
            return "auto"
        try:
            gv = int(clean)
        except ValueError as exc:
            raise ValueError(
                "TARGET_GAME_VERSION must be 'auto' or a positive integer gameVersionId"
            ) from exc
        if gv <= 0:
            raise ValueError("TARGET_GAME_VERSION integer ID must be positive")
        return str(gv)
