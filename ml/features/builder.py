"""Scale-invariant multi-horizon feature builder and exact t+h calendar-day target generator.

Strict design rule: NO raw nominal TL levels (price, USD/TRY, diesel TL, CPI index)
are exposed in feature lists X. Only scale-invariant log returns, ratios, spreads,
volatility, cyclical seasonality, and categorical identities enter the models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config import HORIZONS

CATEGORICAL_FEATURES = ["series_id", "category", "birim"]

PRICE_SEASONALITY_NUMERIC = [
    "ret_1d",
    "ret_2d",
    "ret_3d",
    "ret_7d",
    "ret_14d",
    "ret_21d",
    "ret_28d",
    "ret_56d",
    "log_p_ma7",
    "log_p_ma14",
    "log_p_ma28",
    "vol_7d",
    "vol_28d",
    "hl_spread",
    "pos_in_band",
    "hl_spread_diff_7d",
    "cat_median_ret_7d",
    "rel_ret_7d_vs_cat",
    "cat_dispersion_ret_7d",
    "days_since_prev_obs",
    "sin_doy_1",
    "cos_doy_1",
    "sin_doy_2",
    "cos_doy_2",
    "sin_doy_3",
    "cos_doy_3",
    "sin_dow",
    "cos_dow",
    "month",
    "week_of_year",
    # Added strictly inside each fold by ProductSeasonalEncoder:
    "cat_month_prior",
    "prod_month_prior",
]

MACRO_NUMERIC = [
    "usd_ret_1w",
    "usd_ret_4w",
    "usd_ret_12w",
    "usd_vol_4w",
    "diesel_ret_1w",
    "diesel_ret_4w",
    "diesel_ret_12w",
    "tufe_mom",
    "tufe_yoy",
    "weekly_tufe_drift",
    "ret_28d_minus_tufe",
    "ret_28d_minus_diesel_4w",
    "real_yoy_level_gap",
    "ithal_x_usd_4w",
    "sebze_x_diesel_4w",
]

FEATURE_SETS = {
    "price_seasonality": PRICE_SEASONALITY_NUMERIC + CATEGORICAL_FEATURES,
    "price_seasonality_macro": PRICE_SEASONALITY_NUMERIC + MACRO_NUMERIC + CATEGORICAL_FEATURES,
}

# Mutually exclusive attribution groups covering every feature in FEATURE_SETS["price_seasonality_macro"].
FACTOR_GROUPS: dict[str, list[str]] = {
    "price_momentum": [
        "ret_1d",
        "ret_2d",
        "ret_3d",
        "ret_7d",
        "ret_14d",
        "ret_21d",
        "ret_28d",
        "ret_56d",
        "log_p_ma7",
        "log_p_ma14",
        "log_p_ma28",
        "vol_7d",
        "vol_28d",
        "hl_spread",
        "pos_in_band",
        "hl_spread_diff_7d",
        "cat_median_ret_7d",
        "rel_ret_7d_vs_cat",
        "cat_dispersion_ret_7d",
        "days_since_prev_obs",
    ],
    "seasonality": [
        "sin_doy_1",
        "cos_doy_1",
        "sin_doy_2",
        "cos_doy_2",
        "sin_doy_3",
        "cos_doy_3",
        "sin_dow",
        "cos_dow",
        "month",
        "week_of_year",
        "cat_month_prior",
        "prod_month_prior",
        "series_id",
        "category",
        "birim",
    ],
    "usd": [
        "usd_ret_1w",
        "usd_ret_4w",
        "usd_ret_12w",
        "usd_vol_4w",
        "ithal_x_usd_4w",
    ],
    "diesel": [
        "diesel_ret_1w",
        "diesel_ret_4w",
        "diesel_ret_12w",
        "ret_28d_minus_diesel_4w",
        "sebze_x_diesel_4w",
    ],
    "tufe": [
        "tufe_mom",
        "tufe_yoy",
        "weekly_tufe_drift",
        "ret_28d_minus_tufe",
        "real_yoy_level_gap",
    ],
}

FACTOR_LABELS_TR: dict[str, str] = {
    "price_momentum": "Fiyat Momentumu",
    "seasonality": "Mevsimsellik",
    "usd": "USD/TRY",
    "diesel": "Motorin",
    "tufe": "TÜFE",
}


def build_feature_table(
    cleaned_df: pd.DataFrame,
    macro_daily_df: pd.DataFrame,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Build causal feature table and exact t+h calendar-day targets for all horizons."""
    clean = cleaned_df.loc[cleaned_df["is_clean"]].copy()
    clean["date"] = pd.to_datetime(clean["date"]).dt.normalize()
    clean = clean.sort_values(["series_id", "date"]).reset_index(drop=True)

    series_frames: list[pd.DataFrame] = []
    for _, grp in clean.groupby("series_id", sort=False):
        grp = grp.sort_values("date").copy()
        grp["days_since_prev_obs"] = grp["date"].diff().dt.days.clip(upper=30.0)

        # Intra-day wholesale band ratios on actual trading day t.
        grp["hl_spread"] = (grp["azami_ucret"] - grp["asgari_ucret"]) / np.maximum(
            grp["ortalama_ucret"], 1e-6
        )
        band_width = np.maximum(grp["azami_ucret"] - grp["asgari_ucret"], 1e-6)
        grp["pos_in_band"] = np.where(
            (grp["azami_ucret"] - grp["asgari_ucret"]) > 1e-6,
            (grp["ortalama_ucret"] - grp["asgari_ucret"]) / band_width,
            0.5,
        )

        # Backward-only daily grid SOLELY for past causal lags.
        cal_idx = pd.date_range(grp["date"].min(), grp["date"].max(), freq="D")
        causal = (
            grp.set_index("date")[["ortalama_ucret", "hl_spread"]]
            .reindex(cal_idx)
            .ffill(limit=4)
        )
        causal_yoy = (
            grp.set_index("date")["ortalama_ucret"]
            .reindex(cal_idx)
            .ffill(limit=14)
        )
        p_c = causal["ortalama_ucret"]
        hs_c = causal["hl_spread"]

        lag_df = pd.DataFrame(index=cal_idx)
        for k in (1, 2, 3, 7, 14, 21, 28, 56):
            lag_df[f"ret_{k}d"] = np.log(p_c / p_c.shift(k))
        lag_df["ret_364d"] = np.log(causal_yoy / causal_yoy.shift(364))

        for w in (7, 14, 28):
            ma_w = p_c.rolling(w, min_periods=max(3, w // 2)).mean()
            lag_df[f"log_p_ma{w}"] = np.log(p_c / ma_w)

        ret_1d_c = np.log(p_c / p_c.shift(1))
        lag_df["vol_7d"] = ret_1d_c.rolling(7, min_periods=4).std()
        lag_df["vol_28d"] = ret_1d_c.rolling(28, min_periods=10).std()
        lag_df["hl_spread_diff_7d"] = hs_c - hs_c.shift(7)
        lag_df.index.name = "date"

        merged = grp.merge(lag_df.reset_index(), on="date", how="left")
        series_frames.append(merged)

    feat = pd.concat(series_frames, ignore_index=True)

    # Cross-sectional same-day category context (strictly day t, zero leakage).
    cat_stats = (
        feat.groupby(["date", "category"])["ret_7d"]
        .agg(
            cat_median_ret_7d="median",
            cat_dispersion_ret_7d="std",
        )
        .reset_index()
    )
    feat = feat.merge(cat_stats, on=["date", "category"], how="left")
    feat["rel_ret_7d_vs_cat"] = feat["ret_7d"] - feat["cat_median_ret_7d"]

    # Seasonality harmonics (no raw year feature -> high temporal generalization).
    doy = feat["date"].dt.dayofyear.astype("float64")
    dow = feat["date"].dt.dayofweek.astype("float64")
    for k in (1, 2, 3):
        feat[f"sin_doy_{k}"] = np.sin(2.0 * np.pi * k * doy / 365.25)
        feat[f"cos_doy_{k}"] = np.cos(2.0 * np.pi * k * doy / 365.25)
    feat["sin_dow"] = np.sin(2.0 * np.pi * dow / 7.0)
    feat["cos_dow"] = np.cos(2.0 * np.pi * dow / 7.0)
    feat["month"] = feat["date"].dt.month.astype("int32")
    feat["week_of_year"] = feat["date"].dt.isocalendar().week.astype("int32")

    # Join aligned lagged macro features (zero nominal TL levels kept as features).
    macro = macro_daily_df.copy()
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize()
    feat = feat.merge(macro, on="date", how="left")

    # Domain transmission ratios (scale-invariant combinations of rates).
    feat["weekly_tufe_drift"] = feat["tufe_mom"] * (7.0 / 30.4375)
    tufe_mom_safe = feat["tufe_mom"].clip(lower=-0.5)
    tufe_yoy_safe = feat["tufe_yoy"].clip(lower=-0.5)
    feat["ret_28d_minus_tufe"] = feat["ret_28d"] - np.log1p(tufe_mom_safe)
    feat["ret_28d_minus_diesel_4w"] = feat["ret_28d"] - feat["diesel_ret_4w"]
    feat["real_yoy_level_gap"] = feat["ret_364d"] - np.log1p(tufe_yoy_safe)
    feat["ithal_x_usd_4w"] = (feat["category"] == "İTHAL").astype("float64") * feat["usd_ret_4w"]
    feat["sebze_x_diesel_4w"] = (feat["category"] == "SEBZE").astype("float64") * feat["diesel_ret_4w"]

    feat["current_price_tl"] = feat["ortalama_ucret"].astype("float64")

    # Exact calendar-day targets for every requested horizon (NEVER forward-fill target!).
    for h in horizons:
        tdate_col = f"target_date_{h}d"
        tprice_col = f"target_price_tl_{h}d"
        tret_col = f"target_log_return_{h}d"
        lookup = clean[["series_id", "date", "ortalama_ucret"]].rename(
            columns={"date": tdate_col, "ortalama_ucret": tprice_col}
        )
        feat[tdate_col] = feat["date"] + pd.Timedelta(days=h)
        feat = feat.merge(lookup, on=["series_id", tdate_col], how="left")
        feat[tret_col] = np.where(
            feat[tprice_col].notna() & (feat[tprice_col] > 0) & (feat["current_price_tl"] > 0),
            np.log(feat[tprice_col] / feat["current_price_tl"]),
            np.nan,
        )

    # Default aliases point to 7d if present, else first horizon.
    base_h = 7 if 7 in horizons else horizons[0]
    feat["target_date"] = feat[f"target_date_{base_h}d"]
    feat["target_price_tl"] = feat[f"target_price_tl_{base_h}d"]
    feat["target_log_return"] = feat[f"target_log_return_{base_h}d"]

    # Clean infinities from rare edge cases while preserving genuine NaNs for warm-up lags.
    for col in PRICE_SEASONALITY_NUMERIC + MACRO_NUMERIC:
        if col in feat.columns:
            feat[col] = pd.to_numeric(feat[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    feat = feat.sort_values(["date", "series_id"]).reset_index(drop=True)
    return feat


def prepare_horizon_frame(feat_df: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    """Return a view/copy with target columns & horizon-scaled TÜFE drift set for horizon_days."""
    out = feat_df.copy()
    out["target_date"] = out[f"target_date_{horizon_days}d"]
    out["target_price_tl"] = out[f"target_price_tl_{horizon_days}d"]
    out["target_log_return"] = out[f"target_log_return_{horizon_days}d"]
    out["weekly_tufe_drift"] = out["tufe_mom"] * (float(horizon_days) / 30.4375)
    return out
