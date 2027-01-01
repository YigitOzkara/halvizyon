"""FastAPI application factory with standardized error envelope and static MVP mount."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.config import Settings, get_settings
from backend.app.routers.v1 import refresh_router, router as v1_router


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    app = FastAPI(
        title="HalVizyon API",
        version="2.0.0",
        description=(
            "İzmir Hal 2016–2026 günlük fiyatları + mevsimsellik + USD/TRY + Motorin + TÜFE "
            "tabanlı çok ufuklu (7g / 14g) Ensemble fiyat tahmini ve faktör etki kırılımı API'si."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and "code" in exc.detail and "message" in exc.detail:
            body = {"error": exc.detail}
        else:
            body = {"error": {"code": f"HTTP_{exc.status_code}", "message": str(exc.detail)}}
        return JSONResponse(status_code=exc.status_code, content=body)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": str(exc.errors()),
                }
            },
        )

    app.include_router(refresh_router)
    app.include_router(v1_router)

    if cfg.frontend_dir.exists():
        app.mount("/", StaticFiles(directory=str(cfg.frontend_dir), html=True), name="frontend-mvp")

    return app


app = create_app()
