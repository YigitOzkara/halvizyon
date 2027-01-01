"""FastAPI v2 contract verification tests (7g/14g, showcase, factors, refresh, Chart.js asset)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import create_app


def test_api_v2_endpoints_and_openapi_contract():
    app = create_app()
    client = TestClient(app)

    # OpenAPI schema
    r_oa = client.get("/openapi.json")
    assert r_oa.status_code == 200
    oa = r_oa.json()
    assert oa["openapi"].startswith("3.")
    for path in (
        "/api/v1/health",
        "/api/v1/products",
        "/api/v1/products/{series_id}/history",
        "/api/v1/forecasts",
        "/api/v1/forecasts/{series_id}",
        "/api/v1/forecasts/{series_id}/factors",
        "/api/v1/metrics",
        "/api/refresh",
    ):
        assert path in oa["paths"]

    # Health for both horizons 7 and 14
    for h in (7, 14):
        r_h = client.get("/api/v1/health", params={"horizon": h})
        assert r_h.status_code == 200
        hd = r_h.json()
        assert hd["status"] == "ok"
        assert hd["horizon_days"] == h
        assert hd["active_series_count"] == 84
        assert hd["top_gainer"] is not None
        assert hd["top_loser"] is not None
        assert 7 in hd["active_horizons"] and 14 in hd["active_horizons"]

    # Showcase (10 products) & All (84 products)
    r_show = client.get("/api/v1/products", params={"showcase": True, "horizon": 14})
    assert r_show.status_code == 200
    assert r_show.json()["count"] == 10
    assert all(it["signal"] in ("AL", "BEKLE", "NOTR") for it in r_show.json()["items"])

    r_all = client.get("/api/v1/products", params={"horizon": 7})
    assert r_all.status_code == 200
    assert r_all.json()["count"] == 84
    sid = r_show.json()["items"][0]["series_id"]

    # Factor attribution endpoint for both horizons
    for h in (7, 14):
        r_fac = client.get(f"/api/v1/forecasts/{sid}/factors", params={"horizon": h})
        assert r_fac.status_code == 200
        fac = r_fac.json()
        assert len(fac["factors"]) == 5
        keys = {f["key"] for f in fac["factors"]}
        assert keys == {"price_momentum", "seasonality", "usd", "diesel", "tufe"}
        assert abs(
            fac["base_log_return"] + sum(f["log_contribution"] for f in fac["factors"]) - fac["pred_log_return"]
        ) < 1e-4

    # History (60d and 90d)
    r_hist = client.get(f"/api/v1/products/{sid}/history", params={"days": 60, "horizon": 14})
    assert r_hist.status_code == 200
    hist = r_hist.json()
    assert hist["horizon_days"] == 14
    assert hist["latest_forecast"]["horizon_days"] == 14
    assert hist["latest_forecast"]["p10_price_tl"] <= hist["latest_forecast"]["pred_price_tl"] <= hist["latest_forecast"]["p90_price_tl"]

    # Invalid horizon returns 422 standardized error envelope
    r_bad_h = client.get("/api/v1/products", params={"horizon": 99})
    assert r_bad_h.status_code == 422
    assert r_bad_h.json()["error"]["code"] == "VALIDATION_ERROR"

    # 404 standardized error envelope
    r_404 = client.get("/api/v1/forecasts/NON_EXISTENT_999/factors")
    assert r_404.status_code == 404
    assert r_404.json()["error"]["code"] == "FORECAST_NOT_FOUND"

    # Metrics has both horizons, Ensemble (macro & no-macro), and evaluation/backtest diagnostics
    r_m = client.get("/api/v1/metrics")
    assert r_m.status_code == 200
    mj = r_m.json()
    assert "7" in mj["horizons"] and "14" in mj["horizons"]
    h14 = mj["horizons"]["14"]
    assert "d_ensemble_macro" in h14["holdout"]
    assert "b_ensemble_price_seasonality" in h14["holdout"]
    assert "signal_diagnostics" in h14
    assert "tail_analysis" in h14
    assert "interval_calibration_comparison" in h14
    assert "economic_backtest" in h14

    # Static frontend & vendored Chart.js
    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "chart.umd.min.js" in r_ui.text
    r_cjs = client.get("/src/vendor/chart.umd.min.js")
    assert r_cjs.status_code == 200
    assert len(r_cjs.content) > 100_000
