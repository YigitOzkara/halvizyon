"""TL-space forecasting metrics, dispersion diagnostics, and category stratification."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.config import CATEGORIES


def compute_prediction_dispersion(y_pred_log: np.ndarray) -> dict[str, float]:
    """Summarize predicted percentage change distribution to detect flat collapse."""
    y_p = np.asarray(y_pred_log, dtype="float64")
    y_p = y_p[np.isfinite(y_p)]
    if len(y_p) == 0:
        return {
            "min_pct": 0.0,
            "p10_pct": 0.0,
            "median_pct": 0.0,
            "p90_pct": 0.0,
            "max_pct": 0.0,
            "mean_pct": 0.0,
            "std_pct": 0.0,
            "near_zero_share_pct": 100.0,
        }
    chg_pct = (np.exp(y_p) - 1.0) * 100.0
    return {
        "min_pct": round(float(np.min(chg_pct)), 3),
        "p10_pct": round(float(np.percentile(chg_pct, 10)), 3),
        "median_pct": round(float(np.median(chg_pct)), 3),
        "p90_pct": round(float(np.percentile(chg_pct, 90)), 3),
        "max_pct": round(float(np.max(chg_pct)), 3),
        "mean_pct": round(float(np.mean(chg_pct)), 3),
        "std_pct": round(float(np.std(chg_pct)), 3),
        "near_zero_share_pct": round(float(100.0 * np.mean(np.abs(chg_pct) < 0.10)), 2),
    }


def compute_regression_metrics(
    current_price_tl: np.ndarray,
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    y_p10_log: np.ndarray | None = None,
    y_p90_log: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute MAE, RMSE, sMAPE in TL space + Direction Accuracy + dispersion diagnostics."""
    p_cur = np.asarray(current_price_tl, dtype="float64")
    y_t = np.asarray(y_true_log, dtype="float64")
    y_p = np.asarray(y_pred_log, dtype="float64")

    valid = np.isfinite(p_cur) & (p_cur > 0) & np.isfinite(y_t) & np.isfinite(y_p)
    p_cur = p_cur[valid]
    y_t = y_t[valid]
    y_p = y_p[valid]

    n = int(len(y_t))
    if n == 0:
        return {
            "n_samples": 0,
            "mae_tl": None,
            "rmse_tl": None,
            "smape_pct": None,
            "direction_accuracy_pct": None,
            "direction_accuracy_incl_flat_pct": None,
            "flat_rate_pct": None,
            "pred_dispersion": compute_prediction_dispersion(np.array([])),
        }

    actual_tl = p_cur * np.exp(y_t)
    pred_tl = p_cur * np.exp(y_p)
    abs_err = np.abs(actual_tl - pred_tl)

    mae_tl = float(np.mean(abs_err))
    rmse_tl = float(np.sqrt(np.mean((actual_tl - pred_tl) ** 2)))
    smape_pct = float(100.0 * np.mean(2.0 * abs_err / (np.abs(actual_tl) + np.abs(pred_tl) + 1e-9)))

    # Direction accuracy on strictly non-flat actual price moves.
    non_flat = np.abs(y_t) > 1e-9
    flat_rate_pct = float(100.0 * (1.0 - np.mean(non_flat)))
    if non_flat.any():
        dir_acc = float(100.0 * np.mean((y_p[non_flat] * y_t[non_flat]) > 0.0))
    else:
        dir_acc = None

    sign_t = np.sign(np.where(np.abs(y_t) <= 1e-9, 0.0, y_t))
    sign_p = np.sign(np.where(np.abs(y_p) <= 1e-9, 0.0, y_p))
    dir_acc_incl = float(100.0 * np.mean(sign_t == sign_p))

    out: dict[str, Any] = {
        "n_samples": n,
        "mae_tl": round(mae_tl, 4),
        "rmse_tl": round(rmse_tl, 4),
        "smape_pct": round(smape_pct, 4),
        "direction_accuracy_pct": round(dir_acc, 2) if dir_acc is not None else None,
        "direction_accuracy_incl_flat_pct": round(dir_acc_incl, 2),
        "flat_rate_pct": round(flat_rate_pct, 2),
        "pred_dispersion": compute_prediction_dispersion(y_p),
    }

    if y_p10_log is not None and y_p90_log is not None:
        lo = p_cur * np.exp(np.asarray(y_p10_log, dtype="float64")[valid])
        hi = p_cur * np.exp(np.asarray(y_p90_log, dtype="float64")[valid])
        covered = (actual_tl >= lo - 1e-9) & (actual_tl <= hi + 1e-9)
        width_rel = (hi - lo) / np.maximum(p_cur, 1e-9)
        out["p10_p90_coverage_pct"] = round(float(100.0 * np.mean(covered)), 2)
        out["p10_p90_mean_rel_width_pct"] = round(float(100.0 * np.mean(width_rel)), 2)

    return out


def compute_stratified_metrics(
    eval_df: pd.DataFrame,
    y_pred_log: np.ndarray,
    y_p10_log: np.ndarray | None = None,
    y_p90_log: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute overall ('ALL') plus SEBZE, MEYVE, İTHAL stratified metrics."""
    p_cur = eval_df["current_price_tl"].to_numpy(dtype="float64")
    y_true = eval_df["target_log_return"].to_numpy(dtype="float64")
    cats = eval_df["category"].astype(str).to_numpy()
    y_pred = np.asarray(y_pred_log, dtype="float64")

    results: dict[str, dict[str, Any]] = {
        "ALL": compute_regression_metrics(p_cur, y_true, y_pred, y_p10_log, y_p90_log)
    }
    for cat in CATEGORIES:
        mask = cats == cat
        lo_c = np.asarray(y_p10_log)[mask] if y_p10_log is not None else None
        hi_c = np.asarray(y_p90_log)[mask] if y_p90_log is not None else None
        results[cat] = compute_regression_metrics(
            p_cur[mask], y_true[mask], y_pred[mask], lo_c, hi_c
        )
    return results
