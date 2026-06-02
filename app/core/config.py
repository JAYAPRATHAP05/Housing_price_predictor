from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Housing Price Prediction API"
    app_env: str = "production"
    model_path: Path = Path("models/model.pkl")
    metrics_path: Path = Path("models/metrics.json")
    log_level: str = "INFO"
    batch_prediction_limit: int = Field(default=100, ge=1, le=1000)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="HOUSING_",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
