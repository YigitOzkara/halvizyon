"""Versioned REST v1 API routes + top-level POST /api/refresh for HalVizyon v2."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.app.config import get_settings
from backend.app.dependencies import PredictorPort, get_predictor, reload_predictor
from backend.app.schemas import (
    ErrorEnvelope,
    FactorAttributionResponse,
    ForecastListResponse,
    ForecastResponse,
    HealthResponse,
    MetricsResponse,
    ProductHistoryResponse,
    ProductListResponse,
    RefreshResponse,
)
from ml.inference.predictor import refresh_data_and_serving_window

router = APIRouter(prefix="/api/v1", tags=["v1"])
refresh_router = APIRouter(prefix="/api", tags=["refresh"])


def _validate_horizon_param(horizon: int) -> int:
    if horizon not in (7, 14):
        raise HTTPException(
            status_code=422,
            detail={
                "code": "VALIDATION_ERROR",
                "message": f"Geçersiz ufuk: {horizon}. Yalnızca 7 veya 14 desteklenir.",
            },
        )
    return horizon


def _run_refresh() -> RefreshResponse:
    settings = get_settings()
    result = refresh_data_and_serving_window(
        bundle_path=settings.model_bundle_path,
        serving_window_path=settings.serving_window_path,
    )
    reload_predictor()
    return RefreshResponse(**result)


@refresh_router.post("/refresh", response_model=RefreshResponse)
def refresh_top_level() -> RefreshResponse:
    return _run_refresh()


@router.post("/refresh", response_model=RefreshResponse)
def refresh_v1() -> RefreshResponse:
    return _run_refresh()


@router.get("/health", response_model=HealthResponse)
def health(
    horizon: int = Query(default=7, description="Tahmin ufku: 7 veya 14 gün"),
    predictor: PredictorPort = Depends(get_predictor),
) -> HealthResponse:
    h = _validate_horizon_param(horizon)
    return HealthResponse(**predictor.get_health(horizon=h))


@router.get("/products", response_model=ProductListResponse)
def list_products(
    category: str | None = Query(default=None, description="SEBZE, MEYVE veya İTHAL"),
    q: str | None = Query(default=None, description="Ürün adı arama"),
    horizon: int = Query(default=7, description="Tahmin ufku: 7 veya 14 gün"),
    showcase: bool = Query(default=False, description="Sadece 10 vitrin ürününü döndür"),
    predictor: PredictorPort = Depends(get_predictor),
) -> ProductListResponse:
    h = _validate_horizon_param(horizon)
    items = predictor.list_products(
        category=category,
        query=q,
        horizon=h,
        showcase_only=showcase,
    )
    return ProductListResponse(count=len(items), horizon_days=h, items=items)


@router.get(
    "/products/{series_id}/history",
    response_model=ProductHistoryResponse,
    responses={404: {"model": ErrorEnvelope}},
)
def get_product_history(
    series_id: str,
    days: int = Query(default=90, ge=1, le=90),
    horizon: int = Query(default=7),
    predictor: PredictorPort = Depends(get_predictor),
) -> ProductHistoryResponse:
    h = _validate_horizon_param(horizon)
    data = predictor.get_product_history(series_id=series_id, days=days, horizon=h)
    if data is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "PRODUCT_NOT_FOUND", "message": f"Seri bulunamadı: {series_id}"},
        )
    return ProductHistoryResponse(**data)


@router.get("/forecasts", response_model=ForecastListResponse)
def list_forecasts(
    category: str | None = Query(default=None, description="SEBZE, MEYVE veya İTHAL"),
    horizon: int = Query(default=7),
    predictor: PredictorPort = Depends(get_predictor),
) -> ForecastListResponse:
    h = _validate_horizon_param(horizon)
    items = predictor.get_forecasts(category=category, horizon=h)
    return ForecastListResponse(count=len(items), horizon_days=h, items=items)


@router.get(
    "/forecasts/{series_id}",
    response_model=ForecastResponse,
    responses={404: {"model": ErrorEnvelope}},
)
def get_forecast(
    series_id: str,
    horizon: int = Query(default=7),
    predictor: PredictorPort = Depends(get_predictor),
) -> ForecastResponse:
    h = _validate_horizon_param(horizon)
    data = predictor.get_forecast_for_product(series_id=series_id, horizon=h)
    if data is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "FORECAST_NOT_FOUND", "message": f"Tahmin bulunamadı: {series_id}"},
        )
    return ForecastResponse(**data)


@router.get(
    "/forecasts/{series_id}/factors",
    response_model=FactorAttributionResponse,
    responses={404: {"model": ErrorEnvelope}},
)
def get_forecast_factors(
    series_id: str,
    horizon: int = Query(default=7),
    predictor: PredictorPort = Depends(get_predictor),
) -> FactorAttributionResponse:
    h = _validate_horizon_param(horizon)
    data = predictor.get_factor_attribution(series_id=series_id, horizon=h)
    if data is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "FORECAST_NOT_FOUND", "message": f"Faktör kırılımı bulunamadı: {series_id}"},
        )
    return FactorAttributionResponse(**data)


@router.get("/metrics", response_model=MetricsResponse)
def get_metrics(predictor: PredictorPort = Depends(get_predictor)) -> MetricsResponse:
    return MetricsResponse(**predictor.get_metrics())
