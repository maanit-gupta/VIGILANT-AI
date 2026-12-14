"""API settings, read from environment variables prefixed ``VIGILANT_`` (or a ``.env`` file).

| Variable                 | Default                              | Meaning                                   |
|--------------------------|--------------------------------------|-------------------------------------------|
| ``VIGILANT_CORS_ORIGINS``| ``http://localhost:3000``            | Comma-separated web origins allowed (CORS) |
| ``VIGILANT_CORS_ORIGIN_REGEX`` | unset                          | Optional regex, e.g. Vercel preview URLs   |
| ``VIGILANT_DATASET_PATH``| ``data/demo/transactions.parquet``   | Demo dataset scored at startup             |
| ``VIGILANT_MODEL_PATH``  | ``models/isolation_forest.joblib``   | Isolation Forest artifact (trained if missing) |
| ``VIGILANT_QUEUE_TOP_N`` | ``20``                               | Shops kept in the inspection queue         |
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from typing import Annotated

from engine.generate import DEFAULT_OUT
from engine.model import DEFAULT_MODEL_PATH


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VIGILANT_", env_file=".env", extra="ignore")

    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000"]
    cors_origin_regex: str | None = None
    dataset_path: Path = DEFAULT_OUT
    model_path: Path = DEFAULT_MODEL_PATH
    queue_top_n: int = 20

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, v):
        if isinstance(v, str):
            return [o.strip().rstrip("/") for o in v.split(",") if o.strip()]
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
