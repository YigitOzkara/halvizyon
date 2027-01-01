"""Tests for gap=7/14 chronological splits, Ensemble bundle, non-collapsed dispersion, and factor sum."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from ml.config import (
    METRICS_JSON_PATH,
    MODEL_BUNDLE_PATH,
    SERVING_WINDOW_PARQUET,
)
from ml.modeling.splits import build_holdout_split, build_walk_forward_splits


def test_chronological_splits_have_zero_target_overlap_7d_and_14d():
    dates = pd.date_range("2020-01-01", "2026-12-20", freq="D")
    for h in (7, 14):
        df = pd.DataFrame(
            {
                "date": dates,
                "target_date": dates + pd.Timedelta(days=h),
                "target_log_return": 0.0,
            }
        )
        pre_holdout, holdout = build_holdout_split(df, holdout_days=120, gap_days=h)
        assert df.loc[holdout.train_idx, "target_date"].max() <= df.loc[holdout.val_idx, "date"].min()

        wf = build_walk_forward_splits(pre_holdout, n_folds=5, val_days=120, gap_days=h)
        assert len(wf) == 5
        for sp in wf:
            assert pre_holdout.loc[sp.train_idx, "target_date"].max() <= pre_holdout.loc[sp.val_idx, "date"].min()


def test_artifacts_exist_multihorizon_noncollapsed_and_additive():
    assert MODEL_BUNDLE_PATH.exists(), "models/model_bundle.joblib missing"
    assert METRICS_JSON_PATH.exists(), "models/metrics.json missing"
    assert SERVING_WINDOW_PARQUET.exists(), "data/serving_window.parquet missing"

    bundle = joblib.load(MODEL_BUNDLE_PATH)
    metrics = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
    assert "horizons" in bundle
    for h_key in ("7", "14"):
        assert h_key in bundle["horizons"]
        hb = bundle["horizons"][h_key]
        hm = metrics["horizons"][h_key]
        assert hb["model_name"] in ("b_ensemble_price_seasonality", "d_ensemble_macro")
        assert hb["model_name"] == hm["selected_model"]["name"]
        assert "point_model" in hb and "interval_model" in hb

    for h_key in ("7", "14"):
        hm = metrics["horizons"][h_key]
        sel_key = hm["selected_model"]["name"]
        other_key = (
            "d_ensemble_macro"
            if sel_key == "b_ensemble_price_seasonality"
            else "b_ensemble_price_seasonality"
        )
        assert (
            hm["walk_forward_cv"][sel_key]["ALL"]["rmse_tl"]
            <= hm["walk_forward_cv"][other_key]["ALL"]["rmse_tl"]
        ), f"Selected model {sel_key} is not Walk-Forward CV RMSE winner for {h_key}g"
        for block_name in ("walk_forward_cv", "holdout"):
            block = hm[block_name]
            for model_key in (
                "a_naive_baseline",
                "b_price_seasonality_ridge",
                "b_price_seasonality_lgbm",
                "b_ensemble_price_seasonality",
                "c_full_macro_ridge",
                "c_full_macro_lgbm",
                "d_ensemble_macro",
            ):
                assert model_key in block
                for cat in ("ALL", "SEBZE", "MEYVE", "İTHAL"):
                    assert block[model_key][cat]["n_samples"] > 0

        # New academic & practical evaluation diagnostics
        for req_key in (
            "signal_diagnostics",
            "tail_analysis",
            "interval_calibration_comparison",
            "economic_backtest",
        ):
            assert req_key in hm, f"Missing {req_key} for horizon {h_key}g"

        al_ho = hm["signal_diagnostics"]["holdout"]["d_ensemble_macro"]["ALL"]["al_signal"]
        assert "precision_pct" in al_ho and "recall_pct" in al_ho and "fp" in al_ho
        tail_models = hm["tail_analysis"]["strata"]["ALL"]["models"]
        assert "b_ensemble_price_seasonality" in tail_models and "d_ensemble_macro" in tail_models
        cal_cmp = hm["interval_calibration_comparison"]
        assert "global_conformal" in cal_cmp and "category_conformal_cqr" in cal_cmp
        bt = hm["economic_backtest"]
        assert bt["quantity_kg"] == 500.0
        assert bt["n_products"] == 84
        assert (
            bt["storability_counts"]["DAYANIKLI"] + bt["storability_counts"]["HASSAS"] == 84
        )
        if h_key == "7":
            assert bt["default_durable_cost_pct"] == 1.5
            assert bt["default_perishable_cost_pct"] == 5.0
        else:
            assert bt["default_durable_cost_pct"] == 3.0
            assert bt["default_perishable_cost_pct"] == 10.0

        # Non-collapsed prediction dispersion check on LightGBM L2/Huber & Ensemble
        lgbm_std = hm["holdout"]["c_full_macro_lgbm"]["ALL"]["pred_dispersion"]["std_pct"]
        ens_std = hm["holdout"]["d_ensemble_macro"]["ALL"]["pred_dispersion"]["std_pct"]
        assert lgbm_std > 0.5, f"LightGBM collapsed at {h_key}g: std={lgbm_std}"
        assert ens_std > 0.5, f"Ensemble collapsed at {h_key}g: std={ens_std}"

        # Conformalized p10-p90 coverage remains well-calibrated (~80%)
        cov = hm["interval_holdout_coverage"]["ALL"]["p10_p90_coverage_pct"]
        assert 70.0 <= cov <= 92.0, f"Unexpected p10-p90 coverage at {h_key}g: {cov}%"

    win = pd.read_parquet(SERVING_WINDOW_PARQUET)
    assert len(win) > 0
    assert (pd.to_datetime(win["date"]).max() - pd.to_datetime(win["date"]).min()).days <= 90
    for h in (7, 14):
        assert np.all(np.isfinite(win[f"pred_price_tl_{h}d"]))
        assert np.all(win[f"p10_price_tl_{h}d"] <= win[f"pred_price_tl_{h}d"] + 1e-9)
        assert np.all(win[f"pred_price_tl_{h}d"] <= win[f"p90_price_tl_{h}d"] + 1e-9)

        # Verify exact additive 5-factor identity: base + sum(5 factors) == pred_log_return
        recon = win[f"attrib_base_{h}d"].to_numpy()
        for gk in ("price_momentum", "seasonality", "usd", "diesel", "tufe"):
            recon = recon + win[f"attrib_{gk}_{h}d"].to_numpy()
        max_diff = float(np.max(np.abs(recon - win[f"pred_log_return_{h}d"].to_numpy())))
        assert max_diff < 1e-4, f"Factor attribution sum mismatch at {h}g: max_diff={max_diff}"
