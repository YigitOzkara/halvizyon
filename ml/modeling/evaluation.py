"""Academic & practical evaluation diagnostics for HalVizyon v2.

Includes:
- Product storability classification (DAYANIKLI vs HASSAS)
- Actual 3-class distribution, majority / always-up direction baselines
- "AL" (price surge) signal Precision, Recall, F1, False Positives
- Top-10% tail surge analysis (MAE, RMSE, sMAPE, AL recall)
- 500 kg procurement economic backtest (Strategy A vs B vs C) with
  pre-aggregated per-product ledgers for instant client-side cost sliders.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.config import CATEGORIES, SIGNAL_THRESHOLDS

DEFAULT_SPOILAGE_PCT: dict[int, dict[str, float]] = {
    7: {"DAYANIKLI": 1.5, "HASSAS": 5.0},
    14: {"DAYANIKLI": 3.0, "HASSAS": 10.0},
}

# Exact product-name exclusions that should remain HASSAS even if sharing a stem.
_PERISHABLE_OVERRIDES = (
    "SOĞAN TAZE",
    "SOGAN TAZE",
    "KABAK TAZE",
    "CENNET ELMASI",
)

# Storage-resilient roots, bulbs, pome/citrus fruits, cabbages, and hearty imports.
_DURABLE_KEYWORDS = (
    "PATATES",
    "SOĞAN KURU",
    "SOGAN KURU",
    "SOĞAN KIRMIZI",
    "SOGAN KIRMIZI",
    "SARIMSAK",
    "ELMA",
    "ARMUT",
    "AYVA",
    "LİMON",
    "LIMON",
    "PORTAKAL",
    "MANDALİNA",
    "MANDALINA",
    "GREYFURT",
    "HAVUÇ",
    "HAVUC",
    "PANCAR",
    "TURP",
    "KEREVIZ",
    "KEREVİZ",
    "LAHANA",
    "KABAK BAL",
    "NAR",
    "KESTANE",
    "ZENCEFİL",
    "ZENCEFIL",
    "HINDISTAN CEVIZI",
    "HİNDİSTAN CEVİZİ",
    "KIVI",
    "KİVİ",
    "ANANAS",
)


def classify_storability(mal_adi: str) -> str:
    """Classify an İzmir Hal product as DAYANIKLI (durable) or HASSAS (perishable)."""
    name = str(mal_adi or "").strip().upper().replace("İ", "İ")
    for exc in _PERISHABLE_OVERRIDES:
        if exc in name:
            return "HASSAS"
    for kw in _DURABLE_KEYWORDS:
        if kw in name:
            return "DAYANIKLI"
    return "HASSAS"


def _safe_pct(num: float, den: float) -> float | None:
    if den <= 0:
        return None
    return round(float(100.0 * num / den), 2)


def _compute_signal_block(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    thr_pct: float,
) -> dict[str, Any]:
    valid = np.isfinite(y_true_log) & np.isfinite(y_pred_log)
    yt = y_true_log[valid]
    yp = y_pred_log[valid]
    n = int(len(yt))
    if n == 0:
        return {"n_samples": 0, "threshold_pct": thr_pct}

    actual_chg = (np.exp(yt) - 1.0) * 100.0
    pred_chg = (np.exp(yp) - 1.0) * 100.0

    # 3-class actual distribution using horizon threshold
    up_mask = actual_chg > thr_pct
    down_mask = actual_chg < -thr_pct
    flat_mask = ~(up_mask | down_mask)

    n_up = int(up_mask.sum())
    n_flat = int(flat_mask.sum())
    n_down = int(down_mask.sum())

    c3_counts = {"ARTIS": n_up, "SABIT": n_flat, "DUSUS": n_down}
    maj_3_label = max(c3_counts, key=lambda k: c3_counts[k])
    maj_3_pct = round(100.0 * c3_counts[maj_3_label] / n, 2)

    # Strictly non-flat direction baselines (matching metrics.py direction_accuracy_pct)
    non_flat = np.abs(yt) > 1e-9
    n_nf = int(non_flat.sum())
    if n_nf > 0:
        always_up = float(100.0 * np.mean(yt[non_flat] > 0.0))
        always_down = float(100.0 * np.mean(yt[non_flat] < 0.0))
        maj_dir_class = "UP" if always_up >= always_down else "DOWN"
        maj_dir_acc = max(always_up, always_down)
    else:
        always_up = 0.0
        always_down = 0.0
        maj_dir_class = "UP"
        maj_dir_acc = 0.0

    # "AL" (surge warning) binary classification: pred >= +thr vs actual > +thr
    pred_al = pred_chg >= thr_pct
    tp = int((pred_al & up_mask).sum())
    fp = int((pred_al & (~up_mask)).sum())
    fn = int(((~pred_al) & up_mask).sum())
    tn = int(((~pred_al) & (~up_mask)).sum())
    n_pred_al = int(pred_al.sum())

    precision = _safe_pct(tp, tp + fp)
    recall = _safe_pct(tp, tp + fn)
    f1 = (
        round(float(2.0 * precision * recall / (precision + recall)), 2)
        if precision is not None and recall is not None and (precision + recall) > 0
        else 0.0
    )
    pos_hit_rate = _safe_pct(int((actual_chg[pred_al] > 0.0).sum()), n_pred_al)

    return {
        "n_samples": n,
        "n_non_flat": n_nf,
        "threshold_pct": thr_pct,
        "class_distribution": {
            "up_count": n_up,
            "up_pct": round(100.0 * n_up / n, 2),
            "flat_count": n_flat,
            "flat_pct": round(100.0 * n_flat / n, 2),
            "down_count": n_down,
            "down_pct": round(100.0 * n_down / n, 2),
            "majority_3class_label": maj_3_label,
            "majority_3class_pct": maj_3_pct,
        },
        "direction_baselines": {
            "always_up_dir_acc_pct": round(always_up, 2),
            "always_down_dir_acc_pct": round(always_down, 2),
            "majority_direction_class": maj_dir_class,
            "majority_direction_acc_pct": round(maj_dir_acc, 2),
        },
        "al_signal": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "predicted_al_count": n_pred_al,
            "actual_up_count": n_up,
            "precision_pct": precision,
            "recall_pct": recall,
            "f1_pct": f1,
            "positive_move_hit_rate_pct": pos_hit_rate,
        },
    }


def compute_direction_and_signal_diagnostics(
    eval_df: pd.DataFrame,
    y_pred_log: np.ndarray,
    horizon_days: int,
) -> dict[str, dict[str, Any]]:
    """Compute class distribution, direction baselines, and AL signal metrics across strata."""
    thr_pct = float(SIGNAL_THRESHOLDS.get(horizon_days, 2.0))
    yt = eval_df["target_log_return"].to_numpy(dtype="float64")
    yp = np.asarray(y_pred_log, dtype="float64")
    cats = eval_df["category"].astype(str).to_numpy()

    out: dict[str, dict[str, Any]] = {
        "ALL": _compute_signal_block(yt, yp, thr_pct)
    }
    for cat in CATEGORIES:
        mask = cats == cat
        out[cat] = _compute_signal_block(yt[mask], yp[mask], thr_pct)
    return out


def compute_tail_surge_analysis(
    eval_df: pd.DataFrame,
    preds_by_model: dict[str, np.ndarray],
    horizon_days: int,
    top_pct: float = 10.0,
) -> dict[str, Any]:
    """Evaluate models specifically on the top-10% sharpest actual price surges."""
    thr_pct = float(SIGNAL_THRESHOLDS.get(horizon_days, 2.0))
    p_cur = eval_df["current_price_tl"].to_numpy(dtype="float64")
    yt = eval_df["target_log_return"].to_numpy(dtype="float64")
    cats = eval_df["category"].astype(str).to_numpy()
    actual_chg = (np.exp(yt) - 1.0) * 100.0
    actual_tl = p_cur * np.exp(yt)

    strata: dict[str, Any] = {}
    for stratum in ("ALL",) + CATEGORIES:
        if stratum == "ALL":
            s_mask = np.isfinite(p_cur) & (p_cur > 0) & np.isfinite(yt)
        else:
            s_mask = (cats == stratum) & np.isfinite(p_cur) & (p_cur > 0) & np.isfinite(yt)

        if int(s_mask.sum()) == 0:
            strata[stratum] = {"n_samples": 0, "cutoff_chg_pct": 0.0, "models": {}}
            continue

        cutoff = float(np.percentile(actual_chg[s_mask], 100.0 - top_pct))
        t_mask = s_mask & (actual_chg >= cutoff)
        n_tail = int(t_mask.sum())
        mean_act_chg = float(np.mean(actual_chg[t_mask]))

        models_out: dict[str, dict[str, Any]] = {}
        for m_key, pred_arr in preds_by_model.items():
            yp = np.asarray(pred_arr, dtype="float64")[t_mask]
            pc = p_cur[t_mask]
            at = actual_tl[t_mask]
            pt = pc * np.exp(yp)
            pred_chg = (np.exp(yp) - 1.0) * 100.0
            abs_err = np.abs(at - pt)

            mae_tl = float(np.mean(abs_err))
            rmse_tl = float(np.sqrt(np.mean((at - pt) ** 2)))
            smape_pct = float(100.0 * np.mean(2.0 * abs_err / (np.abs(at) + np.abs(pt) + 1e-9)))
            al_recall = float(100.0 * np.mean(pred_chg >= thr_pct))
            pos_dir_recall = float(100.0 * np.mean(pred_chg > 0.0))

            models_out[m_key] = {
                "n_samples": n_tail,
                "mae_tl": round(mae_tl, 3),
                "rmse_tl": round(rmse_tl, 3),
                "smape_pct": round(smape_pct, 3),
                "mean_pred_chg_pct": round(float(np.mean(pred_chg)), 2),
                "al_recall_pct": round(al_recall, 2),
                "positive_direction_recall_pct": round(pos_dir_recall, 2),
            }

        strata[stratum] = {
            "n_samples": n_tail,
            "cutoff_chg_pct": round(cutoff, 2),
            "mean_actual_chg_pct": round(mean_act_chg, 2),
            "models": models_out,
        }

    return {
        "top_pct": top_pct,
        "threshold_pct": thr_pct,
        "strata": strata,
    }


def compute_economic_backtest(
    eval_df: pd.DataFrame,
    y_pred_log: np.ndarray,
    horizon_days: int,
    quantity_kg: float = 500.0,
    durable_cost_pct: float | None = None,
    perishable_cost_pct: float | None = None,
    active_series_ids: set[str] | None = None,
    active_model_name: str | None = None,
    active_model_display_name: str | None = None,
) -> dict[str, Any]:
    """Simulate 500 kg planned procurement over Holdout: Wait vs Always Early vs HalVizyon."""
    thr_pct = float(SIGNAL_THRESHOLDS.get(horizon_days, 2.0))
    defaults = DEFAULT_SPOILAGE_PCT.get(horizon_days, {"DAYANIKLI": 1.5, "HASSAS": 5.0})
    d_pct = float(defaults["DAYANIKLI"] if durable_cost_pct is None else durable_cost_pct)
    p_pct = float(defaults["HASSAS"] if perishable_cost_pct is None else perishable_cost_pct)

    df = eval_df.copy().reset_index(drop=True)
    yp = np.asarray(y_pred_log, dtype="float64")
    if active_series_ids is not None:
        active_mask = df["series_id"].astype(str).isin(active_series_ids).to_numpy()
        df = df.loc[active_mask].copy().reset_index(drop=True)
        yp = yp[active_mask]
    p_cur = df["current_price_tl"].to_numpy(dtype="float64")
    y_true = df["target_log_return"].to_numpy(dtype="float64")
    p_fut = p_cur * np.exp(y_true)
    pred_chg = (np.exp(yp) - 1.0) * 100.0
    is_al = pred_chg >= thr_pct

    storability_arr = np.array([classify_storability(m) for m in df["mal_adi"].astype(str)])
    cost_rate = np.where(storability_arr == "DAYANIKLI", d_pct / 100.0, p_pct / 100.0)

    valid = np.isfinite(p_cur) & (p_cur > 0) & np.isfinite(p_fut) & np.isfinite(yp)
    df = df.loc[valid].copy().reset_index(drop=True)
    p_cur = p_cur[valid]
    p_fut = p_fut[valid]
    is_al = is_al[valid]
    storability_arr = storability_arr[valid]
    cost_rate = cost_rate[valid]

    cost_wait = quantity_kg * p_fut
    cost_early_all = quantity_kg * p_cur * (1.0 + cost_rate)
    cost_signal = np.where(is_al, cost_early_all, cost_wait)
    unnecessary_al = is_al & (cost_early_all > cost_wait + 1e-9)

    df["_storability"] = storability_arr
    df["_p_cur_q"] = quantity_kg * p_cur
    df["_p_fut_q"] = cost_wait
    df["_cost_early_all"] = cost_early_all
    df["_cost_signal"] = cost_signal
    df["_is_al"] = is_al
    df["_unnecessary_al"] = unnecessary_al
    df["_realized_ret_pct"] = (p_fut / p_cur - 1.0) * 100.0

    # Aggregate compact per-product ledgers for exact live recomputation in UI
    products_out: list[dict[str, Any]] = []
    prod_results_default: list[dict[str, Any]] = []

    for sid, grp in df.groupby("series_id", sort=False):
        al_grp = grp.loc[grp["_is_al"]]
        al_rets = [round(float(v), 1) for v in al_grp["_realized_ret_pct"].tolist()]
        stor = str(grp["_storability"].iloc[0])
        sum_wait = float(grp["_p_fut_q"].sum())
        sum_spot_all = float(grp["_p_cur_q"].sum())
        sum_al_spot = float(al_grp["_p_cur_q"].sum())
        sum_al_target = float(al_grp["_p_fut_q"].sum())
        sum_early_all = float(grp["_cost_early_all"].sum())
        sum_sig = float(grp["_cost_signal"].sum())
        savings_vs_wait = sum_wait - sum_sig
        savings_vs_early = sum_early_all - sum_sig
        n_al = int(len(al_grp))
        n_bad_al = int(grp["_unnecessary_al"].sum())

        meta = {
            "series_id": str(sid),
            "mal_adi": str(grp["mal_adi"].iloc[0]),
            "category": str(grp["category"].iloc[0]),
            "birim": str(grp["birim"].iloc[0]),
            "storability": stor,
            "n_obs": int(len(grp)),
            "n_al": n_al,
        }
        products_out.append(
            {
                **meta,
                "sum_wait_cost_tl": round(sum_wait, 2),
                "sum_spot_all_tl": round(sum_spot_all, 2),
                "sum_al_spot_tl": round(sum_al_spot, 2),
                "sum_al_target_tl": round(sum_al_target, 2),
                "al_realized_rets_pct": al_rets,
            }
        )
        prod_results_default.append(
            {
                **meta,
                "n_unnecessary_al": n_bad_al,
                "cost_wait_tl": round(sum_wait, 2),
                "cost_early_all_tl": round(sum_early_all, 2),
                "cost_signal_tl": round(sum_sig, 2),
                "savings_vs_wait_tl": round(savings_vs_wait, 2),
                "savings_vs_wait_pct": round(100.0 * savings_vs_wait / max(sum_wait, 1e-9), 2),
                "savings_vs_early_tl": round(savings_vs_early, 2),
            }
        )

    tot_wait = float(cost_wait.sum())
    tot_early = float(cost_early_all.sum())
    tot_sig = float(cost_signal.sum())
    sav_wait_tl = tot_wait - tot_sig
    sav_early_tl = tot_early - tot_sig
    n_al_total = int(is_al.sum())
    n_bad_total = int(unnecessary_al.sum())

    sorted_by_sav = sorted(prod_results_default, key=lambda r: r["savings_vs_wait_tl"], reverse=True)
    top_savers = sorted_by_sav[:5]
    top_losers = sorted(prod_results_default, key=lambda r: r["savings_vs_wait_tl"])[:5]

    n_durable_prod = int(sum(1 for p in products_out if p["storability"] == "DAYANIKLI"))
    n_perishable_prod = int(len(products_out) - n_durable_prod)

    return {
        "horizon_days": horizon_days,
        "active_model_name": active_model_name,
        "active_model_display_name": active_model_display_name,
        "threshold_pct": thr_pct,
        "quantity_kg": float(quantity_kg),
        "default_durable_cost_pct": d_pct,
        "default_perishable_cost_pct": p_pct,
        "n_observations": int(len(df)),
        "n_products": int(len(products_out)),
        "storability_counts": {
            "DAYANIKLI": n_durable_prod,
            "HASSAS": n_perishable_prod,
        },
        "default_summary": {
            "strategy_a_wait_cost_tl": round(tot_wait, 2),
            "strategy_b_early_all_cost_tl": round(tot_early, 2),
            "strategy_c_signal_cost_tl": round(tot_sig, 2),
            "savings_vs_wait_tl": round(sav_wait_tl, 2),
            "savings_vs_wait_pct": round(100.0 * sav_wait_tl / max(tot_wait, 1e-9), 2),
            "savings_vs_early_tl": round(sav_early_tl, 2),
            "savings_vs_early_pct": round(100.0 * sav_early_tl / max(tot_early, 1e-9), 2),
            "early_buy_count": n_al_total,
            "unnecessary_early_buy_count": n_bad_total,
            "unnecessary_early_buy_rate_pct": _safe_pct(n_bad_total, n_al_total) or 0.0,
            "top_savers": top_savers,
            "top_losers": top_losers,
        },
        "products": products_out,
    }
