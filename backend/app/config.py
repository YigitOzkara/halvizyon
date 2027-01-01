"""Environment-configurable settings for the FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ml.config import (
    METRICS_JSON_PATH,
    MODEL_BUNDLE_PATH,
    ROOT_DIR,
    SERVING_WINDOW_PARQUET,
)


@dataclass(frozen=True)
class Settings:
    model_bundle_path: Path = Path(os.getenv("HALVIZYON_BUNDLE_PATH", str(MODEL_BUNDLE_PATH)))
    serving_window_path: Path = Path(os.getenv("HALVIZYON_SERVING_WINDOW_PATH", str(SERVING_WINDOW_PARQUET)))
    metrics_json_path: Path = Path(os.getenv("HALVIZYON_METRICS_PATH", str(METRICS_JSON_PATH)))
    frontend_dir: Path = Path(os.getenv("HALVIZYON_FRONTEND_DIR", str(ROOT_DIR / "frontend")))
    cors_origins: tuple[str, ...] = tuple(
        o.strip() for o in os.getenv("HALVIZYON_CORS_ORIGINS", "*").split(",") if o.strip()
    )


def get_settings() -> Settings:
    return Settings()
