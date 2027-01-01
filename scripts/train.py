"""End-to-end HalVizyon v2 multi-horizon training (7g & 14g), L2 LightGBM, Ensemble (+ Makro),
conformalized p10-p90 intervals, exact factor attribution, and artifact export.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.cleaning.hal_cleaner import run_cleaning_pipeline
from ml.config import (
    CATEGORIES,
    CLEANED_HAL_PARQUET,
    CLEANING_AUDIT_JSON,
    CV_FOLDS,
    CV_VAL_DAYS,
    DEFAULT_HORIZON,
    HOLDOUT_DAYS,
    HORIZONS,
    METRICS_JSON_PATH,
    MODEL_BUNDLE_PATH,
    MODEL_REPORT_PATH,
    RAW_HAL_PARQUET,
    SERVING_WINDOW_DAYS,
    SERVING_WINDOW_PARQUET,
    ensure_directories,
)
from ml.features.builder import FEATURE_SETS, build_feature_table, prepare_horizon_frame
from ml.features.macro_align import load_and_align_macro_features
from ml.features.serving import build_serving_window_from_bundle
from ml.modeling.estimators import (
    ConformalQuantileIntervalModel,
    EnsembleLogReturnModel,
    LGBMLogReturnModel,
    RidgeLogReturnModel,
    default_lgbm_huber_params,
    default_lgbm_l2_params,
    optimize_ensemble_weight,
)
from ml.modeling.evaluation import (
    compute_direction_and_signal_diagnostics,
    compute_economic_backtest,
    compute_tail_surge_analysis,
)
from ml.modeling.metrics import compute_stratified_metrics
from ml.modeling.splits import TimeSplit, build_holdout_split, build_walk_forward_splits

logger = logging.getLogger(__name__)


def _evaluate_model_on_splits(
    df: pd.DataFrame,
    splits: list[TimeSplit],
    fit_predict_fn,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], pd.DataFrame, np.ndarray]:
    """Run expanding walk-forward CV and return (pooled_metrics, fold_summaries, oof_df, oof_preds)."""
    oof_frames: list[pd.DataFrame] = []
    oof_preds: list[np.ndarray] = []
    fold_summaries: list[dict[str, Any]] = []

    for sp in splits:
        tr = df.loc[sp.train_idx]
        va = df.loc[sp.val_idx]
        preds = fit_predict_fn(tr, va)
        m = compute_stratified_metrics(va, preds)
        fold_summaries.append(
            {
                "fold": sp.name,
                "train_range": f"{sp.train_start.date()}..{sp.train_end.date()}",
                "val_range": f"{sp.val_start.date()}..{sp.val_end.date()}",
                "gap_days": sp.gap_days,
                "n_train": int(len(tr)),
                "n_val": int(len(va)),
                "ALL": m["ALL"],
            }
        )
        oof_frames.append(va[["date", "category", "current_price_tl", "target_log_return"]])
        oof_preds.append(preds)

    oof_df = pd.concat(oof_frames, ignore_index=True)
    oof_pred_arr = np.concatenate(oof_preds)
    pooled_metrics = compute_stratified_metrics(oof_df, oof_pred_arr)
    return pooled_metrics, fold_summaries, oof_df, oof_pred_arr


def _format_metric_table(
    metrics_map: dict[str, dict[str, dict[str, Any]]],
    labels: dict[str, str],
    category: str = "ALL",
    show_dispersion: bool = False,
) -> str:
    if show_dispersion:
        lines = [
            "| Model | Özellik Seti | N | MAE (TL) | RMSE (TL) | sMAPE (%) | Yön Doğr. (%) | Min % | Max % | Std % | Sıfıra Yakın % |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    else:
        lines = [
            "| Model | Özellik Seti | N | MAE (TL) | RMSE (TL) | sMAPE (%) | Yön Doğr. (%) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    for key, row_label in labels.items():
        if key not in metrics_map:
            continue
        m = metrics_map[key][category]
        model_name, feat_name = row_label.split(" | ")
        da = f"{m['direction_accuracy_pct']:.2f}" if m.get("direction_accuracy_pct") is not None else "—"
        if show_dispersion:
            d = m.get("pred_dispersion") or {}
            lines.append(
                f"| {model_name} | {feat_name} | {m['n_samples']:,} | {m['mae_tl']:.3f} | "
                f"{m['rmse_tl']:.3f} | {m['smape_pct']:.3f} | {da} | "
                f"{d.get('min_pct', 0):.2f} | {d.get('max_pct', 0):.2f} | {d.get('std_pct', 0):.2f} | "
                f"{d.get('near_zero_share_pct', 0):.1f}% |"
            )
        else:
            lines.append(
                f"| {model_name} | {feat_name} | {m['n_samples']:,} | {m['mae_tl']:.3f} | "
                f"{m['rmse_tl']:.3f} | {m['smape_pct']:.3f} | {da} |"
            )
    return "\n".join(lines)


def _train_single_horizon(
    full_df: pd.DataFrame,
    horizon_days: int,
    holdout_days: int,
    cv_folds: int,
    cv_val_days: int,
    trained_at: str,
    active_series_ids: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    gap_days = horizon_days
    logger.info("================ HORIZON %dg (gap=%dg) ================", horizon_days, gap_days)

    h_df = prepare_horizon_frame(full_df, horizon_days)
    labeled_df = h_df.loc[h_df["target_log_return"].notna()].copy().reset_index(drop=True)
    pre_holdout_df, holdout_split = build_holdout_split(
        labeled_df, holdout_days=holdout_days, gap_days=gap_days
    )
    wf_splits = build_walk_forward_splits(
        pre_holdout_df, n_folds=cv_folds, val_days=cv_val_days, gap_days=gap_days
    )
    ho_train = labeled_df.loc[holdout_split.train_idx]
    ho_test = labeled_df.loc[holdout_split.val_idx]

    logger.info(
        "[%dg] Holdout train %s..%s (%d) | test %s..%s (%d)",
        horizon_days,
        holdout_split.train_start.date(),
        holdout_split.train_end.date(),
        len(ho_train),
        holdout_split.val_start.date(),
        holdout_split.val_end.date(),
        len(ho_test),
    )

    wf_results: dict[str, dict[str, dict[str, Any]]] = {}
    wf_folds_detail: dict[str, list[dict[str, Any]]] = {}
    ho_results: dict[str, dict[str, dict[str, Any]]] = {}

    # (a) Naive Baseline
    wf_results["a_naive_baseline"], wf_folds_detail["a_naive_baseline"], _, _ = _evaluate_model_on_splits(
        pre_holdout_df, wf_splits, lambda tr, va: np.zeros(len(va), dtype="float64")
    )
    ho_results["a_naive_baseline"] = compute_stratified_metrics(
        ho_test, np.zeros(len(ho_test), dtype="float64")
    )

    def _tune_ridge(feature_set_name: str, key: str) -> tuple[float, pd.DataFrame, np.ndarray, np.ndarray]:
        cols = FEATURE_SETS[feature_set_name]
        best_alpha = 500.0
        best_rmse = float("inf")
        best_pack = None
        for alpha in (100.0, 500.0, 2000.0):
            m, f, oof_df, oof_pred = _evaluate_model_on_splits(
                pre_holdout_df,
                wf_splits,
                lambda tr, va, a=alpha: RidgeLogReturnModel(cols, alpha=a)
                .fit(tr, tr["target_log_return"])
                .predict(va),
            )
            rmse = m["ALL"]["rmse_tl"]
            disp = m["ALL"]["pred_dispersion"]
            logger.info(
                "  [%dg] Ridge [%s] alpha=%.0f -> CV RMSE=%.3f TL, MAE=%.3f TL, DirAcc=%.2f%%, std=%.2f%%",
                horizon_days, feature_set_name, alpha, rmse, m["ALL"]["mae_tl"],
                m["ALL"]["direction_accuracy_pct"] or 0.0, disp["std_pct"],
            )
            if rmse < best_rmse:
                best_rmse = rmse
                best_alpha = alpha
                best_pack = (m, f, oof_df, oof_pred)

        m, f, oof_df, oof_pred = best_pack  # type: ignore[misc]
        wf_results[key] = m
        wf_folds_detail[key] = f
        ho_model = RidgeLogReturnModel(cols, alpha=best_alpha).fit(ho_train, ho_train["target_log_return"])
        ho_pred = ho_model.predict(ho_test)
        ho_results[key] = compute_stratified_metrics(ho_test, ho_pred)
        return best_alpha, oof_df, oof_pred, ho_pred

    lgbm_configs = {
        "l2_d5_leaves27": default_lgbm_l2_params,
        "huber_d5_leaves27": default_lgbm_huber_params,
    }

    def _tune_lgbm(feature_set_name: str, key: str) -> tuple[str, pd.DataFrame, np.ndarray, np.ndarray]:
        cols = FEATURE_SETS[feature_set_name]
        best_cfg = "l2_d5_leaves27"
        best_rmse = float("inf")
        best_pack = None
        for cfg_name, cfg_fn in lgbm_configs.items():
            m, f, oof_df, oof_pred = _evaluate_model_on_splits(
                pre_holdout_df,
                wf_splits,
                lambda tr, va, p_fn=cfg_fn: LGBMLogReturnModel(cols, params=p_fn())
                .fit(tr, tr["target_log_return"], dates=tr["date"], use_internal_early_stop=True, gap_days=gap_days)
                .predict(va),
            )
            rmse = m["ALL"]["rmse_tl"]
            disp = m["ALL"]["pred_dispersion"]
            logger.info(
                "  [%dg] LightGBM [%s] %s -> CV RMSE=%.3f TL, MAE=%.3f TL, DirAcc=%.2f%%, std=%.2f%%",
                horizon_days, feature_set_name, cfg_name, rmse, m["ALL"]["mae_tl"],
                m["ALL"]["direction_accuracy_pct"] or 0.0, disp["std_pct"],
            )
            if rmse < best_rmse:
                best_rmse = rmse
                best_cfg = cfg_name
                best_pack = (m, f, oof_df, oof_pred)

        m, f, oof_df, oof_pred = best_pack  # type: ignore[misc]
        wf_results[key] = m
        wf_folds_detail[key] = f
        ho_model = LGBMLogReturnModel(cols, params=lgbm_configs[best_cfg]()).fit(
            ho_train, ho_train["target_log_return"], dates=ho_train["date"], use_internal_early_stop=True, gap_days=gap_days
        )
        ho_pred = ho_model.predict(ho_test)
        ho_results[key] = compute_stratified_metrics(ho_test, ho_pred)
        return best_cfg, oof_df, oof_pred, ho_pred

    # (b) Fiyat + Mevsimsellik
    ridge_alpha_b, oof_df_b, oof_ridge_b, ho_ridge_b = _tune_ridge("price_seasonality", "b_price_seasonality_ridge")
    lgbm_cfg_b, _, oof_lgbm_b, ho_lgbm_b = _tune_lgbm("price_seasonality", "b_price_seasonality_lgbm")

    # (b+) Ensemble (Fiyat + Mevsim — makrosuz): CV-optimized weights ONLY
    w_lgbm_b, ens_b_cv_rmse = optimize_ensemble_weight(oof_df_b, oof_ridge_b, oof_lgbm_b)
    w_ridge_b = round(1.0 - w_lgbm_b, 4)
    oof_ens_b = np.clip(w_lgbm_b * oof_lgbm_b + w_ridge_b * oof_ridge_b, -1.2, 1.2)
    ho_ens_b = np.clip(w_lgbm_b * ho_lgbm_b + w_ridge_b * ho_ridge_b, -1.2, 1.2)
    wf_results["b_ensemble_price_seasonality"] = compute_stratified_metrics(oof_df_b, oof_ens_b)
    ho_results["b_ensemble_price_seasonality"] = compute_stratified_metrics(ho_test, ho_ens_b)
    logger.info(
        "  [%dg] Ensemble (Fiyat+Mevsim): w_lgbm=%.3f, w_ridge=%.3f -> CV RMSE=%.3f TL, Holdout RMSE=%.3f TL, DirAcc=%.2f%%",
        horizon_days,
        w_lgbm_b,
        w_ridge_b,
        ens_b_cv_rmse,
        ho_results["b_ensemble_price_seasonality"]["ALL"]["rmse_tl"],
        ho_results["b_ensemble_price_seasonality"]["ALL"]["direction_accuracy_pct"] or 0.0,
    )

    # (c) Fiyat + Mevsimsellik + Makro
    ridge_alpha_c, oof_df_c, oof_ridge_c, ho_ridge_c = _tune_ridge("price_seasonality_macro", "c_full_macro_ridge")
    lgbm_cfg_c, _, oof_lgbm_c, ho_lgbm_c = _tune_lgbm("price_seasonality_macro", "c_full_macro_lgbm")

    # (d) Ensemble (+ Makro): CV-optimized convex blend of Ridge (+ Makro) + LightGBM_L2/Huber (+ Makro)
    w_lgbm, ens_cv_rmse = optimize_ensemble_weight(oof_df_c, oof_ridge_c, oof_lgbm_c)
    w_ridge = round(1.0 - w_lgbm, 4)
    oof_ens = np.clip(w_lgbm * oof_lgbm_c + w_ridge * oof_ridge_c, -1.2, 1.2)
    ho_ens = np.clip(w_lgbm * ho_lgbm_c + w_ridge * ho_ridge_c, -1.2, 1.2)
    wf_results["d_ensemble_macro"] = compute_stratified_metrics(oof_df_c, oof_ens)
    ho_results["d_ensemble_macro"] = compute_stratified_metrics(ho_test, ho_ens)
    logger.info(
        "  [%dg] Ensemble (+ Makro): w_lgbm=%.3f, w_ridge=%.3f -> CV RMSE=%.3f TL, Holdout RMSE=%.3f TL, DirAcc=%.2f%%, std=%.2f%%",
        horizon_days,
        w_lgbm,
        w_ridge,
        ens_cv_rmse,
        ho_results["d_ensemble_macro"]["ALL"]["rmse_tl"],
        ho_results["d_ensemble_macro"]["ALL"]["direction_accuracy_pct"] or 0.0,
        ho_results["d_ensemble_macro"]["ALL"]["pred_dispersion"]["std_pct"],
    )

    # Signal diagnostics (3-class distribution, majority/always-up baselines, AL precision/recall/F1/FP)
    signal_diagnostics = {
        "walk_forward_cv": {
            "d_ensemble_macro": compute_direction_and_signal_diagnostics(oof_df_c, oof_ens, horizon_days),
            "b_ensemble_price_seasonality": compute_direction_and_signal_diagnostics(oof_df_b, oof_ens_b, horizon_days),
        },
        "holdout": {
            "d_ensemble_macro": compute_direction_and_signal_diagnostics(ho_test, ho_ens, horizon_days),
            "b_ensemble_price_seasonality": compute_direction_and_signal_diagnostics(ho_test, ho_ens_b, horizon_days),
        },
    }

    # Top-10% tail surge analysis on Holdout (reporting only)
    ho_naive_pred = np.zeros(len(ho_test), dtype="float64")
    tail_analysis = compute_tail_surge_analysis(
        ho_test,
        preds_by_model={
            "a_naive_baseline": ho_naive_pred,
            "b_ensemble_price_seasonality": ho_ens_b,
            "d_ensemble_macro": ho_ens,
        },
        horizon_days=horizon_days,
        top_pct=10.0,
    )

    # Strict Walk-Forward CV RMSE winner selection between the two ensembles (never Holdout!).
    cv_rmse_nomacro = float(wf_results["b_ensemble_price_seasonality"]["ALL"]["rmse_tl"])
    cv_rmse_macro = float(wf_results["d_ensemble_macro"]["ALL"]["rmse_tl"])
    if cv_rmse_nomacro < cv_rmse_macro:
        winner_key = "b_ensemble_price_seasonality"
        winner_display = "Ensemble (Fiyat + Mevsim)"
        winner_feature_set = "price_seasonality"
        winner_ridge_alpha = ridge_alpha_b
        winner_lgbm_cfg = lgbm_cfg_b
        winner_w_lgbm = w_lgbm_b
        winner_w_ridge = w_ridge_b
    else:
        winner_key = "d_ensemble_macro"
        winner_display = "Ensemble (+ Makro)"
        winner_feature_set = "price_seasonality_macro"
        winner_ridge_alpha = ridge_alpha_c
        winner_lgbm_cfg = lgbm_cfg_c
        winner_w_lgbm = w_lgbm
        winner_w_ridge = w_ridge
    winner_cols = FEATURE_SETS[winner_feature_set]
    logger.info(
        "  [%dg] CV WINNER selected strictly by Walk-Forward CV RMSE: %s (nomacro=%.3f TL vs macro=%.3f TL)",
        horizon_days,
        winner_key,
        cv_rmse_nomacro,
        cv_rmse_macro,
    )

    # Compare Global Conformal vs Category-wise Signed CQR around the CV winner (fit strictly on ho_train cal slice)
    ho_r_model = RidgeLogReturnModel(winner_cols, alpha=winner_ridge_alpha).fit(ho_train, ho_train["target_log_return"])
    ho_l_model = LGBMLogReturnModel(winner_cols, params=lgbm_configs[winner_lgbm_cfg]()).fit(
        ho_train, ho_train["target_log_return"], dates=ho_train["date"], use_internal_early_stop=True, gap_days=gap_days
    )
    ho_ens_model = EnsembleLogReturnModel(ho_r_model, ho_l_model, w_lgbm=winner_w_lgbm)
    ho_ens_pred = ho_ens_model.predict(ho_test)

    ho_interval_global = ConformalQuantileIntervalModel(winner_cols, mode="global")
    ho_interval_global.fit(ho_train, ho_ens_model, cal_days=120, gap_days=gap_days)
    ho_p10_g, ho_p90_g = ho_interval_global.predict_interval(ho_test, ho_ens_pred)
    interval_global_metrics = compute_stratified_metrics(ho_test, ho_ens_pred, ho_p10_g, ho_p90_g)

    ho_interval_cqr = ConformalQuantileIntervalModel(winner_cols, mode="category_signed")
    ho_interval_cqr.fit(ho_train, ho_ens_model, cal_days=120, gap_days=gap_days)
    ho_p10_c, ho_p90_c = ho_interval_cqr.predict_interval(ho_test, ho_ens_pred)
    interval_cqr_metrics = compute_stratified_metrics(ho_test, ho_ens_pred, ho_p10_c, ho_p90_c)

    interval_holdout_metrics = interval_cqr_metrics
    interval_calibration_comparison = {
        "active_model_name": winner_key,
        "width_formula": "ort((p90 - p10) / spot_fiyat) * 100",
        "target_coverage_pct": 80.0,
        "calibration_note": (
            "Her iki kalibrasyon yalnızca eğitim/CV içi son 120 günlük kalibrasyon "
            "diliminde (gap=h) ayarlanır; Holdout sadece nihai raporlamadır."
        ),
        "global_conformal": {
            "label": "Global Conformal (Tek Pad)",
            "pad_by_category": {
                k: round(float(v), 5) for k, v in ho_interval_global.conformal_pad_by_category.items()
            },
            "holdout": interval_global_metrics,
        },
        "category_conformal_cqr": {
            "label": "Kategori Bazlı Signed CQR",
            "pad_by_category": {
                k: round(float(v), 5) for k, v in ho_interval_cqr.conformal_pad_by_category.items()
            },
            "holdout": interval_cqr_metrics,
        },
    }
    logger.info(
        "  [%dg] Holdout p10-p90 GLOBAL: ALL=%.2f%% (w=%.2f%%) | İTHAL=%.2f%% (w=%.2f%%)",
        horizon_days,
        interval_global_metrics["ALL"]["p10_p90_coverage_pct"],
        interval_global_metrics["ALL"]["p10_p90_mean_rel_width_pct"],
        interval_global_metrics["İTHAL"]["p10_p90_coverage_pct"],
        interval_global_metrics["İTHAL"]["p10_p90_mean_rel_width_pct"],
    )
    logger.info(
        "  [%dg] Holdout p10-p90 CQR-CAT: ALL=%.2f%% (w=%.2f%%) | SEBZE=%.2f%%, MEYVE=%.2f%%, İTHAL=%.2f%% (w=%.2f%%)",
        horizon_days,
        interval_cqr_metrics["ALL"]["p10_p90_coverage_pct"],
        interval_cqr_metrics["ALL"]["p10_p90_mean_rel_width_pct"],
        interval_cqr_metrics["SEBZE"]["p10_p90_coverage_pct"],
        interval_cqr_metrics["MEYVE"]["p10_p90_coverage_pct"],
        interval_cqr_metrics["İTHAL"]["p10_p90_coverage_pct"],
        interval_cqr_metrics["İTHAL"]["p10_p90_mean_rel_width_pct"],
    )

    # 500 kg procurement economic backtest on Holdout using CV winner and active products only
    economic_backtest = compute_economic_backtest(
        ho_test,
        ho_ens_pred,
        horizon_days=horizon_days,
        quantity_kg=500.0,
        active_series_ids=active_series_ids,
        active_model_name=winner_key,
        active_model_display_name=winner_display,
    )

    # Refit production CV-winner ensemble and category-signed conformal p10-p90 on FULL labeled_df.
    logger.info("  [%dg] Refitting production %s on %d rows...", horizon_days, winner_display, len(labeled_df))
    final_ridge = RidgeLogReturnModel(winner_cols, alpha=winner_ridge_alpha).fit(labeled_df, labeled_df["target_log_return"])
    final_lgbm = LGBMLogReturnModel(winner_cols, params=lgbm_configs[winner_lgbm_cfg]()).fit(
        labeled_df, labeled_df["target_log_return"], dates=labeled_df["date"], use_internal_early_stop=True, gap_days=gap_days
    )
    final_ens = EnsembleLogReturnModel(final_ridge, final_lgbm, w_lgbm=winner_w_lgbm)

    final_interval = ConformalQuantileIntervalModel(winner_cols, mode="category_signed")
    final_interval.fit(labeled_df, final_ens, cal_days=120, gap_days=gap_days)

    h_bundle = {
        "model_name": winner_key,
        "model_display_name": winner_display,
        "model_family": "ensemble_ridge_lgbm",
        "feature_set": winner_feature_set,
        "feature_columns": winner_cols,
        "horizon_days": horizon_days,
        "gap_days": gap_days,
        "w_lgbm": winner_w_lgbm,
        "w_ridge": winner_w_ridge,
        "hyperparameters": {
            "ridge_alpha": winner_ridge_alpha,
            "lgbm_config": winner_lgbm_cfg,
            "w_lgbm": winner_w_lgbm,
            "w_ridge": winner_w_ridge,
        },
        "trained_at": trained_at,
        "train_min_date": labeled_df["date"].min().strftime("%Y-%m-%d"),
        "train_max_date": labeled_df["date"].max().strftime("%Y-%m-%d"),
        "n_train_rows": int(len(labeled_df)),
        "point_model": final_ens,
        "interval_model": final_interval,
        "empirical_residual_q10": final_interval.empirical_q10_by_category,
        "empirical_residual_q90": final_interval.empirical_q90_by_category,
        "conformal_pad_by_category": final_interval.conformal_pad_by_category,
    }

    h_metrics = {
        "horizon_days": horizon_days,
        "gap_days": gap_days,
        "selected_model": {
            "name": winner_key,
            "display_name": winner_display,
            "family": "ensemble_ridge_lgbm",
            "feature_set": winner_feature_set,
            "w_lgbm": winner_w_lgbm,
            "w_ridge": winner_w_ridge,
            "selection_criterion": "Walk-Forward CV RMSE (TL)",
            "cv_rmse_tl": wf_results[winner_key]["ALL"]["rmse_tl"],
            "cv_mae_tl": wf_results[winner_key]["ALL"]["mae_tl"],
            "cv_smape_pct": wf_results[winner_key]["ALL"]["smape_pct"],
            "cv_direction_accuracy_pct": wf_results[winner_key]["ALL"]["direction_accuracy_pct"],
            "holdout_rmse_tl": ho_results[winner_key]["ALL"]["rmse_tl"],
            "holdout_mae_tl": ho_results[winner_key]["ALL"]["mae_tl"],
            "holdout_smape_pct": ho_results[winner_key]["ALL"]["smape_pct"],
            "holdout_direction_accuracy_pct": ho_results[winner_key]["ALL"]["direction_accuracy_pct"],
        },
        "tuning": {
            "ridge_alpha_b": ridge_alpha_b,
            "ridge_alpha_c": ridge_alpha_c,
            "lgbm_config_b": lgbm_cfg_b,
            "lgbm_config_c": lgbm_cfg_c,
            "ensemble_b_w_lgbm": w_lgbm_b,
            "ensemble_b_w_ridge": w_ridge_b,
            "ensemble_w_lgbm": w_lgbm,
            "ensemble_w_ridge": w_ridge,
        },
        "splits": {
            "holdout": {
                "train_range": f"{holdout_split.train_start.date()}..{holdout_split.train_end.date()}",
                "val_range": f"{holdout_split.val_start.date()}..{holdout_split.val_end.date()}",
                "gap_days": gap_days,
                "n_train": int(len(ho_train)),
                "n_val": int(len(ho_test)),
            },
            "walk_forward_folds": wf_folds_detail["c_full_macro_ridge"],
        },
        "walk_forward_cv": wf_results,
        "holdout": ho_results,
        "signal_diagnostics": signal_diagnostics,
        "tail_analysis": tail_analysis,
        "interval_calibration_comparison": interval_calibration_comparison,
        "interval_holdout_coverage": interval_holdout_metrics,
        "economic_backtest": economic_backtest,
    }
    return h_bundle, h_metrics


def _write_model_report(
    report_path: Path,
    audit: dict[str, Any],
    metrics_payload: dict[str, Any],
) -> None:
    labels = {
        "a_naive_baseline": "Naive Baseline | Yok (P_{t+h}=P_t)",
        "b_price_seasonality_ridge": "Ridge | Fiyat + Mevsimsellik",
        "b_price_seasonality_lgbm": "LightGBM (L2/Huber) | Fiyat + Mevsimsellik",
        "b_ensemble_price_seasonality": "Ensemble (Fiyat + Mevsim) | Makrosuz Ridge + LightGBM",
        "c_full_macro_ridge": "Ridge | Fiyat + Mevsimsellik + Makro",
        "c_full_macro_lgbm": "LightGBM (L2/Huber) | Fiyat + Mevsimsellik + Makro",
        "d_ensemble_macro": "**Ensemble (+ Makro)** | Ridge + LightGBM harmanı",
    }

    lines = [
        "# HalVizyon v2 — Çok Ufuklu Model Eğitim ve Ablasyon Raporu",
        "",
        f"**Oluşturulma Zamanı:** `{metrics_payload['trained_at']}`  ",
        "**Ufuklar:** `7 gün (gap=7)` ve `14 gün (gap=14)`  ",
        "**Seçim Ölçütü:** Walk-Forward CV `RMSE (TL)` (koşullu ortalama tahmini; L1 medyan çökmesi giderildi)  ",
        "**Servis Modeli:** **`Ensemble (+ Makro)`** = CV üzerinde optimize edilen `Ridge (+ Makro) + LightGBM_L2/Huber (+ Makro)` ağırlıklı harmanı + exact 5-faktör katkı kırılımı",
        "",
        "---",
        "",
        "## 1. Veri Özeti ve Temizlik Denetimi",
        "",
        f"- **Tarih Aralığı (Temiz):** `{audit['clean_min_date']}` – `{audit['clean_max_date']}` (`{audit['clean_unique_days']:,}` açık bülten günü)",
        f"- **Ham Satır:** `{audit['raw_rows']:,}` → **Temiz Satır:** `{audit['clean_rows']:,}` (koruma oranı: `%{audit['retention_rate_pct']}`)",
        f"- **Son Gün (`{audit['latest_day']}`) Aktif Ürün:** `{audit['latest_day_product_count']}` (`{audit['latest_day_category_counts']}`)",
        f"- **Birim Kırılımı:** `{audit['unit_breakdown_clean']}`",
        "",
    ]

    for h_key in sorted(metrics_payload["horizons"].keys(), key=int):
        hm = metrics_payload["horizons"][h_key]
        sel = hm["selected_model"]
        wf = hm["walk_forward_cv"]
        ho = hm["holdout"]
        cov = hm["interval_holdout_coverage"]
        lines.extend(
            [
                "---",
                "",
                f"## Ufuk: {h_key} Gün (`gap={hm['gap_days']} gün`)",
                "",
                f"- **Ensemble Ağırlıkları:** `w_lgbm = {sel['w_lgbm']}`, `w_ridge = {sel['w_ridge']}` (Ridge `alpha={hm['tuning']['ridge_alpha_c']}`, LightGBM `{hm['tuning']['lgbm_config_c']}`)",
                f"- **Holdout Penceresi:** `{hm['splits']['holdout']['val_range']}` (`N={hm['splits']['holdout']['n_val']:,}`)",
                "",
                f"### {h_key}g Walk-Forward CV — Genel (Tahmin Dağılımı Dahil)",
                "",
                _format_metric_table(wf, labels, "ALL", show_dispersion=True),
                "",
                f"### {h_key}g Holdout Test — Genel (Tahmin Dağılımı Dahil)",
                "",
                _format_metric_table(ho, labels, "ALL", show_dispersion=True),
                "",
                f"### {h_key}g Holdout Test — Kategori Kırılımı",
                "",
            ]
        )
        for cat in CATEGORIES:
            lines.extend([f"#### {h_key}g Holdout — {cat}", "", _format_metric_table(ho, labels, cat), ""])

        lines.extend(
            [
                f"### {h_key}g Yön Baz Çizgileri ve `AL` (Zam Uyarısı) Sinyali Başarısı (Holdout)",
                "",
            ]
        )
        sel_key = sel["name"]
        sd_ho = hm["signal_diagnostics"]["holdout"][sel_key]["ALL"]
        cd = sd_ho["class_distribution"]
        db = sd_ho["direction_baselines"]
        al = sd_ho["al_signal"]
        lines.extend(
            [
                f"- **Gerçek Sınıf Dağılımı (`±%{sd_ho['threshold_pct']}`):** Artış `%{cd['up_pct']}` ({cd['up_count']:,}) · Sabit `%{cd['flat_pct']}` ({cd['flat_count']:,}) · Düşüş `%{cd['down_pct']}` ({cd['down_count']:,})",
                f"- **Yön Baz Çizgileri (Non-flat):** Her Zaman Artacak `%{db['always_up_dir_acc_pct']}` · Çoğunluk Sınıfı ({db['majority_direction_class']}) `%{db['majority_direction_acc_pct']}` · **{sel['display_name']}** Yön Doğr. `%{ho[sel_key]['ALL']['direction_accuracy_pct']}`",
                f"- **`AL` Sinyali (Aktif Model: {sel['display_name']}):** Precision `%{al['precision_pct']}` · Recall `%{al['recall_pct']}` · F1 `%{al['f1_pct']}` · TP `{al['tp']:,}` · Yanlış Alarm (FP) `{al['fp']:,}` · Pozitif Yön İsabeti `%{al['positive_move_hit_rate_pct']}`",
                "",
                f"### {h_key}g Büyük Fiyat Artışları (Ani Zam — Üst %{hm['tail_analysis']['top_pct']:.0f} Holdout)",
                "",
                "| Model | N | Eşik (%) | Ort. Gerçek (%) | Ort. Tahmin (%) | MAE (TL) | RMSE (TL) | AL Recall (%) | Poz. Yön Recall (%) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        t_all = hm["tail_analysis"]["strata"]["ALL"]
        for mk, mlbl in (
            ("a_naive_baseline", "Naive Baseline"),
            ("b_ensemble_price_seasonality", "Ensemble (Fiyat + Mevsim)"),
            ("d_ensemble_macro", "**Ensemble (+ Makro)**"),
        ):
            tm = t_all["models"][mk]
            lines.append(
                f"| {mlbl} | {tm['n_samples']:,} | {t_all['cutoff_chg_pct']:.2f} | {t_all['mean_actual_chg_pct']:.2f} | "
                f"{tm['mean_pred_chg_pct']:.2f} | {tm['mae_tl']:.3f} | {tm['rmse_tl']:.3f} | "
                f"{tm['al_recall_pct']:.2f} | {tm['positive_direction_recall_pct']:.2f} |"
            )

        cal_cmp = hm["interval_calibration_comparison"]
        lines.extend(
            [
                "",
                f"### {h_key}g Tahmin Aralığı (`p10–p90`) Keskinlik ve Kalibrasyon Karşılaştırması",
                "",
                f"- **Göreli Bant Genişliği Formülü:** `{cal_cmp['width_formula']}`",
                f"- **Kalibrasyon İlkesi:** {cal_cmp['calibration_note']}",
                "",
                "| Kategori | N | Global Kapsama (%) | Global Genişlik (%) | Global Pad | Kat. CQR Kapsama (%) | Kat. CQR Genişlik (%) | Kat. CQR Pad |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        g_ho = cal_cmp["global_conformal"]["holdout"]
        c_ho = cal_cmp["category_conformal_cqr"]["holdout"]
        g_pads = cal_cmp["global_conformal"]["pad_by_category"]
        c_pads = cal_cmp["category_conformal_cqr"]["pad_by_category"]
        for cat in ("ALL",) + CATEGORIES:
            gp = f"{g_pads[cat]:+.4f}" if cat in g_pads else "—"
            cp = f"{c_pads[cat]:+.4f}" if cat in c_pads else "—"
            lines.append(
                f"| {cat} | {c_ho[cat]['n_samples']:,} | "
                f"{g_ho[cat]['p10_p90_coverage_pct']:.2f} | {g_ho[cat]['p10_p90_mean_rel_width_pct']:.2f} | {gp} | "
                f"{c_ho[cat]['p10_p90_coverage_pct']:.2f} | {c_ho[cat]['p10_p90_mean_rel_width_pct']:.2f} | {cp} |"
            )

        bt = hm["economic_backtest"]
        bs = bt["default_summary"]
        lines.extend(
            [
                "",
                f"### {h_key}g 500 kg Alım Stratejisi Backtesti (Holdout — Son 120 Gün)",
                "",
                f"- **Varsayılan Fire/Depolama:** Dayanıklı `%{bt['default_durable_cost_pct']}` ({bt['storability_counts']['DAYANIKLI']} ürün) · Hassas `%{bt['default_perishable_cost_pct']}` ({bt['storability_counts']['HASSAS']} ürün)",
                f"- **Toplam İşlem:** `{bt['n_observations']:,}` · **Erken Alım (`AL`):** `{bs['early_buy_count']:,}` · **Gereksiz/Zararlı Erken Alım:** `{bs['unnecessary_early_buy_count']:,}` (`%{bs['unnecessary_early_buy_rate_pct']}`)",
                "",
                "| Strateji | Toplam Maliyet (TL) | Strateji C Farkı (TL) | Strateji C Tasarruf (%) |",
                "|---|---:|---:|---:|",
                f"| A — Her Zaman Bekle (T+{h_key}g) | {bs['strategy_a_wait_cost_tl']:,.2f} | {bs['savings_vs_wait_tl']:+,.2f} | {bs['savings_vs_wait_pct']:+.2f}% |",
                f"| B — Her Zaman Erken Al (T + Fire) | {bs['strategy_b_early_all_cost_tl']:,.2f} | {bs['savings_vs_early_tl']:+,.2f} | {bs['savings_vs_early_pct']:+.2f}% |",
                f"| **C — HalVizyon Sinyali (AL ise Erken)** | **{bs['strategy_c_signal_cost_tl']:,.2f}** | 0,00 | 0,00% |",
                "",
            ]
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train HalVizyon v2 multi-horizon Ensemble models.")
    parser.add_argument("--raw-parquet", type=Path, default=RAW_HAL_PARQUET)
    parser.add_argument("--holdout-days", type=int, default=HOLDOUT_DAYS)
    parser.add_argument("--cv-folds", type=int, default=CV_FOLDS)
    parser.add_argument("--cv-val-days", type=int, default=CV_VAL_DAYS)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    ensure_directories()

    logger.info("Step 1: Cleaning raw İzmir Hal data from %s", args.raw_parquet)
    cleaned_df, audit = run_cleaning_pipeline(
        raw_parquet=args.raw_parquet,
        cleaned_parquet=CLEANED_HAL_PARQUET,
        audit_json=CLEANING_AUDIT_JSON,
    )

    logger.info("Step 2: Aligning lagged weekly USD/TRY, weekly Motorin, and release-dated TÜFE")
    macro_daily = load_and_align_macro_features(save_weekly=True)

    logger.info("Step 3: Building scale-invariant feature table for horizons %s", HORIZONS)
    full_df = build_feature_table(cleaned_df, macro_daily, horizons=HORIZONS)
    active_series_ids = set(
        full_df.loc[full_df["date"] == full_df["date"].max(), "series_id"].astype(str).unique()
    )
    logger.info("Active products on latest bulletin (%s): %d", full_df["date"].max().date(), len(active_series_ids))
    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    horizons_bundle: dict[str, Any] = {}
    horizons_metrics: dict[str, Any] = {}
    for h in HORIZONS:
        hb, hm = _train_single_horizon(
            full_df=full_df,
            horizon_days=h,
            holdout_days=args.holdout_days,
            cv_folds=args.cv_folds,
            cv_val_days=args.cv_val_days,
            trained_at=trained_at,
            active_series_ids=active_series_ids,
        )
        horizons_bundle[str(h)] = hb
        horizons_metrics[str(h)] = hm

    default_b = horizons_bundle[str(DEFAULT_HORIZON)]
    bundle = {
        "default_horizon": DEFAULT_HORIZON,
        "horizons": horizons_bundle,
        # Top-level backward-compatible aliases pointing to default 7d bundle:
        "model_name": default_b["model_name"],
        "model_display_name": default_b["model_display_name"],
        "model_family": default_b["model_family"],
        "feature_set": default_b["feature_set"],
        "feature_columns": default_b["feature_columns"],
        "horizon_days": DEFAULT_HORIZON,
        "trained_at": trained_at,
        "train_min_date": default_b["train_min_date"],
        "train_max_date": default_b["train_max_date"],
        "n_train_rows": default_b["n_train_rows"],
        "point_model": default_b["point_model"],
        "interval_model": default_b["interval_model"],
    }
    MODEL_BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)
    logger.info("Saved multi-horizon model bundle to %s (%.2f MB)", MODEL_BUNDLE_PATH, MODEL_BUNDLE_PATH.stat().st_size / 1e6)

    logger.info("Step 5: Building 90-day multi-horizon serving window with exact 5-factor attributions...")
    serving_df = build_serving_window_from_bundle(
        cleaned_df=cleaned_df,
        macro_daily_df=macro_daily,
        bundle=bundle,
        window_days=SERVING_WINDOW_DAYS,
    )
    serving_df.to_parquet(SERVING_WINDOW_PARQUET, index=False, compression="snappy")
    logger.info(
        "Saved serving window to %s (%d rows, %s..%s, %.2f MB)",
        SERVING_WINDOW_PARQUET,
        len(serving_df),
        serving_df["date"].min().date(),
        serving_df["date"].max().date(),
        SERVING_WINDOW_PARQUET.stat().st_size / 1e6,
    )

    default_m = horizons_metrics[str(DEFAULT_HORIZON)]
    metrics_payload: dict[str, Any] = {
        "trained_at": trained_at,
        "default_horizon": DEFAULT_HORIZON,
        "horizon_days": DEFAULT_HORIZON,
        "gap_days": default_m["gap_days"],
        "cleaning_audit": audit,
        "horizons": horizons_metrics,
        # Top-level aliases pointing to default 7d metrics for backward compatibility:
        "selected_model": default_m["selected_model"],
        "tuning": default_m["tuning"],
        "splits": default_m["splits"],
        "walk_forward_cv": default_m["walk_forward_cv"],
        "holdout": default_m["holdout"],
        "signal_diagnostics": default_m["signal_diagnostics"],
        "tail_analysis": default_m["tail_analysis"],
        "interval_calibration_comparison": default_m["interval_calibration_comparison"],
        "interval_holdout_coverage": default_m["interval_holdout_coverage"],
        "economic_backtest": default_m["economic_backtest"],
    }
    METRICS_JSON_PATH.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_model_report(MODEL_REPORT_PATH, audit, metrics_payload)

    for h_key in sorted(horizons_metrics.keys(), key=int):
        hm = horizons_metrics[h_key]
        print(f"\n=== HORIZON {h_key}g WALK-FORWARD CV (ALL) ===")
        for k, m in hm["walk_forward_cv"].items():
            a = m["ALL"]
            d = a["pred_dispersion"]
            print(
                f"  {k:30s} | MAE={a['mae_tl']:.3f} | RMSE={a['rmse_tl']:.3f} | "
                f"sMAPE={a['smape_pct']:.3f}% | Dir={a['direction_accuracy_pct']}% | std={d['std_pct']:.2f}%"
            )
        print(f"=== HORIZON {h_key}g HOLDOUT TEST (ALL) ===")
        for k, m in hm["holdout"].items():
            a = m["ALL"]
            d = a["pred_dispersion"]
            print(
                f"  {k:30s} | MAE={a['mae_tl']:.3f} | RMSE={a['rmse_tl']:.3f} | "
                f"sMAPE={a['smape_pct']:.3f}% | Dir={a['direction_accuracy_pct']}% | std={d['std_pct']:.2f}%"
            )
        sel_key = hm["selected_model"]["name"]
        sel_disp = hm["selected_model"]["display_name"]
        sd_ho = hm["signal_diagnostics"]["holdout"][sel_key]["ALL"]
        print(f"  >>> ACTIVE CV WINNER ({h_key}g): {sel_key} ({sel_disp})")
        al = sd_ho["al_signal"]
        db = sd_ho["direction_baselines"]
        cd = sd_ho["class_distribution"]
        print(
            f"  [Signal {h_key}g] Up={cd['up_pct']}% / Flat={cd['flat_pct']}% / Down={cd['down_pct']}% | "
            f"AlwaysUp={db['always_up_dir_acc_pct']}% | MajDir({db['majority_direction_class']})={db['majority_direction_acc_pct']}%"
        )
        print(
            f"  [AL {h_key}g] Precision={al['precision_pct']}% | Recall={al['recall_pct']}% | "
            f"F1={al['f1_pct']}% | TP={al['tp']} | FP={al['fp']} | PosHit={al['positive_move_hit_rate_pct']}%"
        )
        t_all = hm["tail_analysis"]["strata"]["ALL"]
        print(f"  [Tail Top 10% {h_key}g] cutoff=+{t_all['cutoff_chg_pct']}% | mean_actual=+{t_all['mean_actual_chg_pct']}%")
        for mk in ("a_naive_baseline", "b_ensemble_price_seasonality", "d_ensemble_macro"):
            tm = t_all["models"][mk]
            print(
                f"    {mk:30s} | MAE={tm['mae_tl']:.3f} | RMSE={tm['rmse_tl']:.3f} | "
                f"AL_Recall={tm['al_recall_pct']}% | PosDirRecall={tm['positive_direction_recall_pct']}%"
            )
        cal = hm["interval_calibration_comparison"]
        g_all, g_ith = cal["global_conformal"]["holdout"]["ALL"], cal["global_conformal"]["holdout"]["İTHAL"]
        c_all, c_ith = cal["category_conformal_cqr"]["holdout"]["ALL"], cal["category_conformal_cqr"]["holdout"]["İTHAL"]
        print(
            f"  [p10-p90 {h_key}g] GLOBAL ALL={g_all['p10_p90_coverage_pct']}% (w={g_all['p10_p90_mean_rel_width_pct']}%) | "
            f"İTHAL={g_ith['p10_p90_coverage_pct']}% (w={g_ith['p10_p90_mean_rel_width_pct']}%)"
        )
        print(
            f"  [p10-p90 {h_key}g] CQR-CAT ALL={c_all['p10_p90_coverage_pct']}% (w={c_all['p10_p90_mean_rel_width_pct']}%) | "
            f"İTHAL={c_ith['p10_p90_coverage_pct']}% (w={c_ith['p10_p90_mean_rel_width_pct']}%)"
        )
        bs = hm["economic_backtest"]["default_summary"]
        print(
            f"  [Backtest 500kg {h_key}g] Wait={bs['strategy_a_wait_cost_tl']:,.0f} TL | "
            f"Early={bs['strategy_b_early_all_cost_tl']:,.0f} TL | "
            f"Signal={bs['strategy_c_signal_cost_tl']:,.0f} TL | "
            f"vsWait={bs['savings_vs_wait_tl']:+,.0f} TL ({bs['savings_vs_wait_pct']:+.2f}%) | "
            f"vsEarly={bs['savings_vs_early_tl']:+,.0f} TL ({bs['savings_vs_early_pct']:+.2f}%) | "
            f"AL={bs['early_buy_count']} (bad={bs['unnecessary_early_buy_count']}, {bs['unnecessary_early_buy_rate_pct']}%)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
