"""Dependency injection port separating FastAPI from the ML bundle implementation."""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from backend.app.config import get_settings
from ml.inference.predictor import BundlePredictor


class PredictorPort(Protocol):
    def get_health(self, horizon: int = 7) -> dict: ...
    def list_products(
        self,
        category: str | None = None,
        query: str | None = None,
        horizon: int = 7,
        showcase_only: bool = False,
    ) -> list[dict]: ...
    def get_forecast_for_product(self, series_id: str, horizon: int = 7) -> dict | None: ...
    def get_forecasts(self, category: str | None = None, horizon: int = 7) -> list[dict]: ...
    def get_factor_attribution(self, series_id: str, horizon: int = 7) -> dict | None: ...
    def get_product_history(self, series_id: str, days: int = 90, horizon: int = 7) -> dict | None: ...
    def get_metrics(self) -> dict: ...


@lru_cache(maxsize=1)
def get_predictor() -> PredictorPort:
    settings = get_settings()
    return BundlePredictor(
        bundle_path=settings.model_bundle_path,
        serving_window_path=settings.serving_window_path,
        metrics_path=settings.metrics_json_path,
    )


def reload_predictor() -> PredictorPort:
    get_predictor.cache_clear()
    return get_predictor()
