"""Shared serving window generator used by both scripts/train.py and POST /api/refresh."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.config import HORIZONS, SERVING_WINDOW_DAYS
from ml.features.builder import FACTOR_GROUPS, build_feature_table, prepare_horizon_frame


def build_serving_window_from_bundle(
    cleaned_df: pd.DataFrame,
    macro_daily_df: pd.DataFrame,
    bundle: dict[str, Any],
    window_days: int = SERVING_WINDOW_DAYS,
) -> pd.DataFrame:
    """Generate slim 90-day serving dataframe with predictions, p10-p90, and 5-factor attributions for all horizons."""
    horizons_map: dict[str, Any] = bundle.get("horizons") or {}
    horizons = tuple(sorted(int(k) for k in horizons_map.keys())) if horizons_map else HORIZONS

    full_df = build_feature_table(cleaned_df, macro_daily_df, horizons=horizons)
    max_obs_date = full_df["date"].max()
    win_start = max_obs_date - pd.Timedelta(days=window_days - 1)
    base_win = full_df.loc[full_df["date"] >= win_start].copy().reset_index(drop=True)

    keep_cols = [
        "date",
        "series_id",
        "mal_id",
        "mal_adi",
        "category",
        "birim",
        "asgari_ucret",
        "azami_ucret",
        "current_price_tl",
        "usd_ret_1w",
        "usd_ret_4w",
        "usd_ret_12w",
        "diesel_ret_1w",
        "diesel_ret_4w",
        "diesel_ret_12w",
        "tufe_mom",
        "tufe_yoy",
    ]
    out_df = base_win[keep_cols].copy()
    cur_p = base_win["current_price_tl"].to_numpy(dtype="float64")

    for h in horizons:
        h_key = str(h)
        h_bundle = horizons_map[h_key]
        h_frame = prepare_horizon_frame(base_win, h)
        point_model = h_bundle["point_model"]
        interval_model = h_bundle["interval_model"]

        y_hat = point_model.predict(h_frame)
        p10_log, p90_log = interval_model.predict_interval(h_frame, y_hat)

        out_df[f"target_date_{h}d"] = h_frame["target_date"]
        out_df[f"target_price_tl_{h}d"] = h_frame["target_price_tl"]
        out_df[f"target_log_return_{h}d"] = h_frame["target_log_return"]
        out_df[f"pred_log_return_{h}d"] = y_hat
        out_df[f"pred_price_tl_{h}d"] = cur_p * np.exp(y_hat)
        out_df[f"p10_price_tl_{h}d"] = cur_p * np.exp(p10_log)
        out_df[f"p90_price_tl_{h}d"] = cur_p * np.exp(p90_log)

        # Exact additive 5-factor contributions in log-return space.
        contrib_df, base_arr = point_model.predict_feature_contributions(h_frame)
        out_df[f"attrib_base_{h}d"] = base_arr
        for grp_name in ("price_momentum", "seasonality", "usd", "diesel", "tufe"):
            cols = [c for c in FACTOR_GROUPS[grp_name] if c in contrib_df.columns]
            out_df[f"attrib_{grp_name}_{h}d"] = (
                contrib_df[cols].sum(axis=1).to_numpy(dtype="float64") if cols else 0.0
            )

    # Default backward-compatible alias for 7d
    base_h = 7 if 7 in horizons else horizons[0]
    out_df["target_date"] = out_df[f"target_date_{base_h}d"]
    out_df["target_price_tl"] = out_df[f"target_price_tl_{base_h}d"]
    out_df["target_log_return"] = out_df[f"target_log_return_{base_h}d"]
    out_df["pred_log_return_7d"] = out_df[f"pred_log_return_{base_h}d"]
    out_df["pred_price_tl_7d"] = out_df[f"pred_price_tl_{base_h}d"]
    out_df["p10_price_tl_7d"] = out_df[f"p10_price_tl_{base_h}d"]
    out_df["p90_price_tl_7d"] = out_df[f"p90_price_tl_{base_h}d"]

    return out_df.sort_values(["series_id", "date"]).reset_index(drop=True)
