"""Artifact-backed multi-horizon predictor with factor attribution and incremental refresh."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.cleaning.hal_cleaner import run_cleaning_pipeline
from ml.config import (
    CLEANED_HAL_PARQUET,
    CLEANING_AUDIT_JSON,
    DEFAULT_HORIZON,
    END_DATE,
    HORIZONS,
    METRICS_JSON_PATH,
    MODEL_BUNDLE_PATH,
    RAW_HAL_PARQUET,
    SERVING_WINDOW_DAYS,
    SERVING_WINDOW_PARQUET,
    SHOWCASE_SERIES_IDS,
    SIGNAL_THRESHOLDS,
    START_DATE,
)
from ml.features.builder import FACTOR_LABELS_TR
from ml.features.macro_align import load_and_align_macro_features
from ml.features.serving import build_serving_window_from_bundle
from ml.ingestion.izmir_hal import fetch_izmir_hal_range
from ml.ingestion.macro import fetch_all_macro

logger = logging.getLogger(__name__)

_FACTOR_KEYS = ("price_momentum", "seasonality", "usd", "diesel", "tufe")
_SHOWCASE_SET = set(SHOWCASE_SERIES_IDS)


def _signal_for_change(chg_pct: float, horizon: int) -> str:
    thr = SIGNAL_THRESHOLDS.get(horizon, 2.0)
    if chg_pct >= thr:
        return "AL"
    if chg_pct <= -thr:
        return "BEKLE"
    return "NOTR"


def _round_opt(val: Any, ndigits: int = 5) -> float | None:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return None
    try:
        f = float(val)
        return round(f, ndigits) if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


class BundlePredictor:
    """Thread-safe read-only serving interface over multi-horizon HalVizyon artifacts."""

    def __init__(
        self,
        bundle_path: Path = MODEL_BUNDLE_PATH,
        serving_window_path: Path = SERVING_WINDOW_PARQUET,
        metrics_path: Path = METRICS_JSON_PATH,
    ) -> None:
        self.bundle_path = Path(bundle_path)
        self.serving_window_path = Path(serving_window_path)
        self.metrics_path = Path(metrics_path)

        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found: {self.bundle_path}")
        if not self.serving_window_path.exists():
            raise FileNotFoundError(f"Serving window not found: {self.serving_window_path}")

        self.bundle: dict[str, Any] = joblib.load(self.bundle_path)
        self.window_df: pd.DataFrame = pd.read_parquet(self.serving_window_path)
        self.window_df["date"] = pd.to_datetime(self.window_df["date"])
        for h in self.available_horizons:
            tcol = f"target_date_{h}d"
            if tcol in self.window_df.columns:
                self.window_df[tcol] = pd.to_datetime(self.window_df[tcol])
        self.window_df = self.window_df.sort_values(["series_id", "date"]).reset_index(drop=True)

        self.metrics: dict[str, Any] = (
            json.loads(self.metrics_path.read_text(encoding="utf-8"))
            if self.metrics_path.exists()
            else {}
        )

        # Filter to products active on the latest bulletin date (84 products on 2026-12-31)
        # so top gainers/losers and KPI counts never include stale seasonal items.
        latest_date = self.window_df["date"].max()
        self._latest_df = (
            self.window_df.loc[self.window_df["date"] == latest_date]
            .sort_values(["category", "mal_adi", "birim"])
            .reset_index(drop=True)
        )
        self._latest_by_id = {str(r["series_id"]): r for _, r in self._latest_df.iterrows()}

    @property
    def available_horizons(self) -> list[int]:
        h_map = self.bundle.get("horizons") or {}
        if h_map:
            return sorted(int(k) for k in h_map.keys())
        return [int(self.bundle.get("horizon_days", DEFAULT_HORIZON))]

    def _validate_horizon(self, horizon: int) -> int:
        if horizon not in self.available_horizons:
            raise ValueError(
                f"Desteklenmeyen ufuk: {horizon}. Geçerli değerler: {self.available_horizons}"
            )
        return int(horizon)

    def _h_bundle(self, horizon: int) -> dict[str, Any]:
        h_map = self.bundle.get("horizons") or {}
        if str(horizon) in h_map:
            return h_map[str(horizon)]
        return self.bundle

    def _row_forecast_metrics(self, r: pd.Series, horizon: int) -> dict[str, Any]:
        h = self._validate_horizon(horizon)
        cur_p = float(r["current_price_tl"])
        log_col = f"pred_log_return_{h}d"
        pred_col = f"pred_price_tl_{h}d"
        p10_col = f"p10_price_tl_{h}d"
        p90_col = f"p90_price_tl_{h}d"
        td_col = f"target_date_{h}d"

        pred_log = float(r[log_col]) if log_col in r.index else float(r["pred_log_return_7d"])
        pred_p = float(r[pred_col]) if pred_col in r.index else float(r["pred_price_tl_7d"])
        p10_p = float(r[p10_col]) if p10_col in r.index else float(r["p10_price_tl_7d"])
        p90_p = float(r[p90_col]) if p90_col in r.index else float(r["p90_price_tl_7d"])
        tdate_val = r[td_col] if td_col in r.index else r["target_date"]
        tdate_str = pd.to_datetime(tdate_val).strftime("%Y-%m-%d")
        chg_pct = 100.0 * (pred_p / cur_p - 1.0)

        return {
            "pred_log_return": pred_log,
            "pred_price_tl": pred_p,
            "p10_price_tl": p10_p,
            "p90_price_tl": p90_p,
            "expected_change_pct": chg_pct,
            "target_date": tdate_str,
            "signal": _signal_for_change(chg_pct, h),
        }

    def get_health(self, horizon: int = DEFAULT_HORIZON) -> dict[str, Any]:
        h = self._validate_horizon(horizon)
        hb = self._h_bundle(h)
        products = self.list_products(horizon=h)
        cat_counts: dict[str, int] = {}
        for p in products:
            cat_counts[p["category"]] = cat_counts.get(p["category"], 0) + 1

        top_gainer = max(products, key=lambda x: x["expected_change_pct"]) if products else None
        top_loser = min(products, key=lambda x: x["expected_change_pct"]) if products else None

        latest_row = self._latest_df.sort_values("date").iloc[-1] if not self._latest_df.empty else None
        macro_summary = (
            {
                "usd_ret_1w": _round_opt(latest_row.get("usd_ret_1w"), 5),
                "usd_ret_4w": _round_opt(latest_row.get("usd_ret_4w"), 5),
                "diesel_ret_4w": _round_opt(latest_row.get("diesel_ret_4w"), 5),
                "tufe_mom": _round_opt(latest_row.get("tufe_mom"), 5),
                "tufe_yoy": _round_opt(latest_row.get("tufe_yoy"), 5),
            }
            if latest_row is not None
            else {}
        )

        return {
            "status": "ok",
            "model_name": str(hb.get("model_name", "d_ensemble_macro")),
            "model_display_name": str(hb.get("model_display_name", "Ensemble (+ Makro)")),
            "feature_set": str(hb.get("feature_set", "price_seasonality_macro")),
            "horizon_days": h,
            "active_horizons": self.available_horizons,
            "ensemble_weights": {
                "w_lgbm": hb.get("w_lgbm"),
                "w_ridge": hb.get("w_ridge"),
            },
            "trained_at": self.bundle.get("trained_at"),
            "data_max_date": self.window_df["date"].max().strftime("%Y-%m-%d"),
            "serving_window_days": int(self.window_df["date"].nunique()),
            "active_series_count": int(len(self._latest_df)),
            "showcase_count": sum(1 for p in products if p["is_showcase"]),
            "category_counts": cat_counts,
            "signal_threshold_pct": SIGNAL_THRESHOLDS.get(h, 2.0),
            "top_gainer": top_gainer,
            "top_loser": top_loser,
            "macro_summary": macro_summary,
        }

    def list_products(
        self,
        category: str | None = None,
        query: str | None = None,
        horizon: int = DEFAULT_HORIZON,
        showcase_only: bool = False,
    ) -> list[dict[str, Any]]:
        h = self._validate_horizon(horizon)
        df = self._latest_df
        if showcase_only:
            df = df.loc[df["series_id"].isin(_SHOWCASE_SET)]
        if category:
            cat_u = category.strip().upper()
            if cat_u == "ITHAL":
                cat_u = "İTHAL"
            df = df.loc[df["category"] == cat_u]
        if query:
            q = query.strip().upper()
            df = df.loc[df["mal_adi"].astype(str).str.upper().str.contains(q, regex=False)]

        out: list[dict[str, Any]] = []
        for _, r in df.iterrows():
            fm = self._row_forecast_metrics(r, h)
            sid = str(r["series_id"])
            out.append(
                {
                    "series_id": sid,
                    "mal_id": int(r["mal_id"]),
                    "mal_adi": str(r["mal_adi"]),
                    "category": str(r["category"]),
                    "birim": str(r["birim"]),
                    "is_showcase": sid in _SHOWCASE_SET,
                    "last_date": r["date"].strftime("%Y-%m-%d"),
                    "target_date": fm["target_date"],
                    "horizon_days": h,
                    "current_price_tl": round(float(r["current_price_tl"]), 2),
                    "asgari_ucret": round(float(r["asgari_ucret"]), 2),
                    "azami_ucret": round(float(r["azami_ucret"]), 2),
                    "pred_price_tl": round(fm["pred_price_tl"], 2),
                    "pred_price_tl_7d": round(float(r["pred_price_tl_7d"]), 2),
                    "p10_price_tl": round(fm["p10_price_tl"], 2),
                    "p90_price_tl": round(fm["p90_price_tl"], 2),
                    "expected_change_pct": round(fm["expected_change_pct"], 2),
                    "signal": fm["signal"],
                }
            )
        return out

    def get_factor_attribution(
        self,
        series_id: str,
        horizon: int = DEFAULT_HORIZON,
    ) -> dict[str, Any] | None:
        h = self._validate_horizon(horizon)
        r = self._latest_by_id.get(series_id)
        if r is None:
            return None
        hb = self._h_bundle(h)
        fm = self._row_forecast_metrics(r, h)
        y_hat = fm["pred_log_return"]
        exp_chg_pct = fm["expected_change_pct"]
        scale = (exp_chg_pct / y_hat) if abs(y_hat) > 1e-7 else 100.0

        base_col = f"attrib_base_{h}d"
        base_log = float(r[base_col]) if base_col in r.index else 0.0
        factors = []
        for k in _FACTOR_KEYS:
            col = f"attrib_{k}_{h}d"
            log_val = float(r[col]) if col in r.index else 0.0
            factors.append(
                {
                    "key": k,
                    "label": FACTOR_LABELS_TR[k],
                    "log_contribution": round(log_val, 6),
                    "pct_impact": round(log_val * scale, 3),
                }
            )

        dominant = max(factors, key=lambda it: abs(it["pct_impact"])) if factors else None
        return {
            "series_id": str(r["series_id"]),
            "mal_adi": str(r["mal_adi"]),
            "category": str(r["category"]),
            "birim": str(r["birim"]),
            "as_of_date": r["date"].strftime("%Y-%m-%d"),
            "target_date": fm["target_date"],
            "horizon_days": h,
            "model_name": str(hb.get("model_name", "d_ensemble_macro")),
            "model_display_name": str(hb.get("model_display_name", "Ensemble (+ Makro)")),
            "ensemble_weights": {
                "w_lgbm": hb.get("w_lgbm"),
                "w_ridge": hb.get("w_ridge"),
            },
            "base_log_return": round(base_log, 6),
            "base_pct": round(base_log * scale, 3),
            "pred_log_return": round(y_hat, 6),
            "expected_change_pct": round(exp_chg_pct, 2),
            "dominant_driver": dominant["label"] if dominant else None,
            "dominant_impact_pct": dominant["pct_impact"] if dominant else 0.0,
            "factors": factors,
        }

    def get_forecast_for_product(
        self,
        series_id: str,
        horizon: int = DEFAULT_HORIZON,
    ) -> dict[str, Any] | None:
        h = self._validate_horizon(horizon)
        r = self._latest_by_id.get(series_id)
        if r is None:
            return None
        hb = self._h_bundle(h)
        fm = self._row_forecast_metrics(r, h)
        sid = str(r["series_id"])
        return {
            "series_id": sid,
            "mal_id": int(r["mal_id"]),
            "mal_adi": str(r["mal_adi"]),
            "category": str(r["category"]),
            "birim": str(r["birim"]),
            "is_showcase": sid in _SHOWCASE_SET,
            "as_of_date": r["date"].strftime("%Y-%m-%d"),
            "target_date": fm["target_date"],
            "horizon_days": h,
            "current_price_tl": round(float(r["current_price_tl"]), 2),
            "asgari_ucret": round(float(r["asgari_ucret"]), 2),
            "azami_ucret": round(float(r["azami_ucret"]), 2),
            "pred_log_return": round(fm["pred_log_return"], 5),
            "pred_price_tl": round(fm["pred_price_tl"], 2),
            "p10_price_tl": round(fm["p10_price_tl"], 2),
            "p90_price_tl": round(fm["p90_price_tl"], 2),
            # Backward-compatible 7d-named aliases populated for active horizon:
            "pred_log_return_7d": round(fm["pred_log_return"], 5),
            "pred_price_tl_7d": round(fm["pred_price_tl"], 2),
            "p10_price_tl_7d": round(fm["p10_price_tl"], 2),
            "p90_price_tl_7d": round(fm["p90_price_tl"], 2),
            "expected_change_pct": round(fm["expected_change_pct"], 2),
            "signal": fm["signal"],
            "model_name": str(hb.get("model_name", "d_ensemble_macro")),
            "model_display_name": str(hb.get("model_display_name", "Ensemble (+ Makro)")),
            "feature_set": str(hb.get("feature_set", "price_seasonality_macro")),
            "macro_context": {
                "usd_ret_1w": _round_opt(r.get("usd_ret_1w"), 5),
                "usd_ret_4w": _round_opt(r.get("usd_ret_4w"), 5),
                "diesel_ret_4w": _round_opt(r.get("diesel_ret_4w"), 5),
                "tufe_mom": _round_opt(r.get("tufe_mom"), 5),
                "tufe_yoy": _round_opt(r.get("tufe_yoy"), 5),
            },
        }

    def get_forecasts(
        self,
        category: str | None = None,
        horizon: int = DEFAULT_HORIZON,
    ) -> list[dict[str, Any]]:
        products = self.list_products(category=category, horizon=horizon)
        return [
            fc
            for p in products
            if (fc := self.get_forecast_for_product(p["series_id"], horizon=horizon)) is not None
        ]

    def get_product_history(
        self,
        series_id: str,
        days: int = 90,
        horizon: int = DEFAULT_HORIZON,
    ) -> dict[str, Any] | None:
        h = self._validate_horizon(horizon)
        if series_id not in self._latest_by_id:
            return None
        sub = self.window_df.loc[self.window_df["series_id"] == series_id].sort_values("date")
        max_date = sub["date"].max()
        cutoff = max_date - pd.Timedelta(days=max(1, min(days, 90)) - 1)
        sub = sub.loc[sub["date"] >= cutoff]

        meta = self._latest_by_id[series_id]
        points = []
        for _, r in sub.iterrows():
            fm = self._row_forecast_metrics(r, h)
            points.append(
                {
                    "date": r["date"].strftime("%Y-%m-%d"),
                    "asgari_ucret": round(float(r["asgari_ucret"]), 2),
                    "ortalama_ucret": round(float(r["current_price_tl"]), 2),
                    "azami_ucret": round(float(r["azami_ucret"]), 2),
                    "pred_price_tl": round(fm["pred_price_tl"], 2),
                    "p10_price_tl": round(fm["p10_price_tl"], 2),
                    "p90_price_tl": round(fm["p90_price_tl"], 2),
                    "pred_price_tl_7d": round(float(r["pred_price_tl_7d"]), 2),
                    "p10_price_tl_7d": round(float(r["p10_price_tl_7d"]), 2),
                    "p90_price_tl_7d": round(float(r["p90_price_tl_7d"]), 2),
                }
            )
        return {
            "series_id": str(meta["series_id"]),
            "mal_adi": str(meta["mal_adi"]),
            "category": str(meta["category"]),
            "birim": str(meta["birim"]),
            "horizon_days": h,
            "points": points,
            "latest_forecast": self.get_forecast_for_product(series_id, horizon=h),
        }

    def get_metrics(self) -> dict[str, Any]:
        return self.metrics


def refresh_data_and_serving_window(
    bundle_path: Path = MODEL_BUNDLE_PATH,
    serving_window_path: Path = SERVING_WINDOW_PARQUET,
) -> dict[str, Any]:
    """Incrementally fetch latest Hal/macro rows, re-clean, and rebuild serving_window.parquet."""
    target_end = max(END_DATE, date.today().isoformat())

    hal_status: dict[str, Any] = {}
    newly_200 = 0
    try:
        hal_res = fetch_izmir_hal_range(
            start_date=START_DATE,
            end_date=target_end,
            concurrency=4,
            verify_endpoint=False,
        )
        newly_200 = int(hal_res.get("newly_fetched_200", 0))
        hal_status = {
            "ok": True,
            "skipped_cached_days": hal_res.get("skipped_cached_days", 0),
            "newly_fetched_200": newly_200,
            "newly_fetched_204": hal_res.get("newly_fetched_204", 0),
            "max_bulten_date": hal_res.get("max_bulten_date"),
        }
    except Exception as exc:
        logger.warning("İzmir Hal refresh warning (continuing with cached Parquet): %s", exc)
        hal_status = {"ok": False, "warning": str(exc)}

    # Refresh macro only when new market days arrived or if any macro CSV is missing.
    macro_status: dict[str, Any] = {"skipped_up_to_date": True}
    if newly_200 > 0:
        try:
            macro_res = fetch_all_macro()
            macro_status = {k: bool(v.get("ok")) for k, v in macro_res.get("status", {}).items()}
        except Exception as exc:
            logger.warning("Macro refresh warning (continuing with local CSVs): %s", exc)
            macro_status = {"warning": str(exc)}

    # Fast path when no new open market days arrived and cleaned/serving files already exist.
    if newly_200 == 0 and CLEANED_HAL_PARQUET.exists() and serving_window_path.exists():
        win = pd.read_parquet(serving_window_path, columns=["date", "series_id"])
        win["date"] = pd.to_datetime(win["date"])
        max_dt = win["date"].max()
        audit_clean_rows = 0
        if CLEANING_AUDIT_JSON.exists():
            audit_clean_rows = int(json.loads(CLEANING_AUDIT_JSON.read_text(encoding="utf-8")).get("clean_rows", 0))
        return {
            "status": "ok",
            "data_max_date": max_dt.strftime("%Y-%m-%d"),
            "serving_rows": int(len(win)),
            "active_series_count": int(win.loc[win["date"] == max_dt, "series_id"].nunique()),
            "hal_refresh": hal_status,
            "macro_refresh": macro_status,
            "clean_rows": audit_clean_rows,
        }

    cleaned_df, audit = run_cleaning_pipeline(
        raw_parquet=RAW_HAL_PARQUET,
        cleaned_parquet=CLEANED_HAL_PARQUET,
        audit_json=CLEANING_AUDIT_JSON,
    )
    macro_daily = load_and_align_macro_features(save_weekly=True, end_date=target_end)
    bundle = joblib.load(bundle_path)
    serving_df = build_serving_window_from_bundle(
        cleaned_df=cleaned_df,
        macro_daily_df=macro_daily,
        bundle=bundle,
        window_days=SERVING_WINDOW_DAYS,
    )
    serving_df.to_parquet(serving_window_path, index=False, compression="snappy")

    max_dt = serving_df["date"].max()
    return {
        "status": "ok",
        "data_max_date": max_dt.strftime("%Y-%m-%d"),
        "serving_rows": int(len(serving_df)),
        "active_series_count": int(serving_df.loc[serving_df["date"] == max_dt, "series_id"].nunique()),
        "hal_refresh": hal_status,
        "macro_refresh": macro_status,
        "clean_rows": int(audit["clean_rows"]),
    }
