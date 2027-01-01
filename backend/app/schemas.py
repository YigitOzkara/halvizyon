"""Pydantic v2 API contract schemas for HalVizyon v2 (multi-horizon, factors, refresh)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorEnvelope(BaseModel):
    error: ErrorBody


class MacroContext(BaseModel):
    usd_ret_1w: float | None = None
    usd_ret_4w: float | None = None
    diesel_ret_4w: float | None = None
    tufe_mom: float | None = None
    tufe_yoy: float | None = None


class ProductSummary(BaseModel):
    series_id: str
    mal_id: int
    mal_adi: str
    category: str
    birim: str
    is_showcase: bool = False
    last_date: str
    target_date: str
    horizon_days: int
    current_price_tl: float
    asgari_ucret: float
    azami_ucret: float
    pred_price_tl: float
    pred_price_tl_7d: float
    p10_price_tl: float
    p90_price_tl: float
    expected_change_pct: float
    signal: str


class ProductListResponse(BaseModel):
    count: int
    horizon_days: int = 7
    items: list[ProductSummary]


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])
    model_name: str | None = None
    model_display_name: str | None = None
    feature_set: str | None = None
    horizon_days: int = 7
    active_horizons: list[int] = Field(default_factory=lambda: [7, 14])
    ensemble_weights: dict[str, Any] = Field(default_factory=dict)
    trained_at: str | None = None
    data_max_date: str | None = None
    serving_window_days: int | None = None
    active_series_count: int | None = None
    showcase_count: int | None = None
    category_counts: dict[str, int] = Field(default_factory=dict)
    signal_threshold_pct: float | None = None
    top_gainer: ProductSummary | None = None
    top_loser: ProductSummary | None = None
    macro_summary: MacroContext = Field(default_factory=MacroContext)


class ForecastResponse(BaseModel):
    series_id: str
    mal_id: int
    mal_adi: str
    category: str
    birim: str
    is_showcase: bool = False
    as_of_date: str
    target_date: str
    horizon_days: int
    current_price_tl: float
    asgari_ucret: float
    azami_ucret: float
    pred_log_return: float
    pred_price_tl: float
    p10_price_tl: float
    p90_price_tl: float
    pred_log_return_7d: float
    pred_price_tl_7d: float
    p10_price_tl_7d: float
    p90_price_tl_7d: float
    expected_change_pct: float
    signal: str
    model_name: str
    model_display_name: str
    feature_set: str
    macro_context: MacroContext


class ForecastListResponse(BaseModel):
    count: int
    horizon_days: int = 7
    items: list[ForecastResponse]


class FactorItem(BaseModel):
    key: str
    label: str
    log_contribution: float
    pct_impact: float


class FactorAttributionResponse(BaseModel):
    series_id: str
    mal_adi: str
    category: str
    birim: str
    as_of_date: str
    target_date: str
    horizon_days: int
    model_name: str
    model_display_name: str
    ensemble_weights: dict[str, Any] = Field(default_factory=dict)
    base_log_return: float
    base_pct: float
    pred_log_return: float
    expected_change_pct: float
    dominant_driver: str | None = None
    dominant_impact_pct: float = 0.0
    factors: list[FactorItem]


class HistoryPoint(BaseModel):
    date: str
    asgari_ucret: float
    ortalama_ucret: float
    azami_ucret: float
    pred_price_tl: float
    p10_price_tl: float
    p90_price_tl: float
    pred_price_tl_7d: float
    p10_price_tl_7d: float
    p90_price_tl_7d: float


class ProductHistoryResponse(BaseModel):
    series_id: str
    mal_adi: str
    category: str
    birim: str
    horizon_days: int = 7
    points: list[HistoryPoint]
    latest_forecast: ForecastResponse | None = None


class RefreshResponse(BaseModel):
    status: str
    data_max_date: str
    serving_rows: int
    active_series_count: int
    hal_refresh: dict[str, Any] = Field(default_factory=dict)
    macro_refresh: dict[str, Any] = Field(default_factory=dict)
    clean_rows: int


class MetricsResponse(BaseModel):
    trained_at: str | None = None
    default_horizon: int | None = None
    horizon_days: int | None = None
    gap_days: int | None = None
    selected_model: dict[str, Any] = Field(default_factory=dict)
    tuning: dict[str, Any] = Field(default_factory=dict)
    splits: dict[str, Any] = Field(default_factory=dict)
    cleaning_audit: dict[str, Any] = Field(default_factory=dict)
    horizons: dict[str, Any] = Field(default_factory=dict)
    walk_forward_cv: dict[str, Any] = Field(default_factory=dict)
    holdout: dict[str, Any] = Field(default_factory=dict)
    interval_holdout_coverage: dict[str, Any] = Field(default_factory=dict)
