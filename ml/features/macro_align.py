"""Leak-free macro alignment (Rule 3):
- Weekly USD/TRY and Motorin: compute log returns & 4w volatility on W-MON weeks,
  apply shift(1), and join backward with pandas.merge_asof(..., direction="backward").
- Monthly TÜFE: align strictly from release_date forward with NO linear interpolation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import (
    DIESEL_DAILY_CSV,
    DIESEL_WEEKLY_CSV,
    END_DATE,
    START_DATE,
    TUFE_MONTHLY_CSV,
    USDTRY_DAILY_CSV,
    USDTRY_WEEKLY_CSV,
)


def build_weekly_usd(daily_usd: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily USD/TRY to Monday-anchored weekly bars and compute lagged rates."""
    df = daily_usd.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    df["usd_try"] = pd.to_numeric(df["usd_try"], errors="coerce")
    df = df.dropna(subset=["usd_try"])
    df = df.loc[df["usd_try"] > 0]

    wk = (
        df.set_index("date")["usd_try"]
        .resample("W-MON", label="left", closed="left")
        .last()
        .dropna()
        .to_frame(name="usd_try_week_close")
    )
    wk["usd_ret_1w"] = np.log(wk["usd_try_week_close"] / wk["usd_try_week_close"].shift(1))
    wk["usd_ret_4w"] = np.log(wk["usd_try_week_close"] / wk["usd_try_week_close"].shift(4))
    wk["usd_ret_12w"] = np.log(wk["usd_try_week_close"] / wk["usd_try_week_close"].shift(12))
    wk["usd_vol_4w"] = wk["usd_ret_1w"].rolling(4, min_periods=4).std()

    # Strictly shift(1) so week starting Monday t only sees completed week t-7..t-1.
    shifted = wk.shift(1).reset_index().rename(columns={"date": "week_date"})
    return shifted


def build_weekly_diesel(daily_diesel: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily İzmir Motorin prices to Monday-anchored weekly bars with shift(1)."""
    df = daily_diesel.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    df["diesel_tl_per_liter"] = pd.to_numeric(df["diesel_tl_per_liter"], errors="coerce")
    df = df.dropna(subset=["diesel_tl_per_liter"])
    df = df.loc[df["diesel_tl_per_liter"] > 0]

    wk = (
        df.set_index("date")["diesel_tl_per_liter"]
        .resample("W-MON", label="left", closed="left")
        .last()
        .dropna()
        .to_frame(name="diesel_week_close")
    )
    wk["diesel_ret_1w"] = np.log(wk["diesel_week_close"] / wk["diesel_week_close"].shift(1))
    wk["diesel_ret_4w"] = np.log(wk["diesel_week_close"] / wk["diesel_week_close"].shift(4))
    wk["diesel_ret_12w"] = np.log(wk["diesel_week_close"] / wk["diesel_week_close"].shift(12))

    shifted = wk.shift(1).reset_index().rename(columns={"date": "week_date"})
    return shifted


def align_macro_daily(
    daily_usd: pd.DataFrame,
    daily_diesel: pd.DataFrame,
    monthly_tufe: pd.DataFrame,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Align lagged weekly USD, weekly Motorin, and release-dated monthly TÜFE onto daily dates."""
    usd_wk = build_weekly_usd(daily_usd)
    diesel_wk = build_weekly_diesel(daily_diesel)

    tufe = monthly_tufe.copy()
    tufe["release_date"] = pd.to_datetime(tufe["release_date"])
    tufe["tufe_mom"] = pd.to_numeric(tufe["tufe_mom"], errors="coerce")
    tufe["tufe_yoy"] = pd.to_numeric(tufe["tufe_yoy"], errors="coerce")
    tufe = tufe.dropna(subset=["release_date"]).sort_values("release_date")

    cal = pd.DataFrame({"date": pd.date_range(start=start_date, end=end_date, freq="D")})
    cal = pd.merge_asof(
        cal.sort_values("date"),
        usd_wk[["week_date", "usd_ret_1w", "usd_ret_4w", "usd_ret_12w", "usd_vol_4w"]].sort_values("week_date"),
        left_on="date",
        right_on="week_date",
        direction="backward",
    ).drop(columns=["week_date"])

    cal = pd.merge_asof(
        cal.sort_values("date"),
        diesel_wk[["week_date", "diesel_ret_1w", "diesel_ret_4w", "diesel_ret_12w"]].sort_values("week_date"),
        left_on="date",
        right_on="week_date",
        direction="backward",
    ).drop(columns=["week_date"])

    # Stepwise forward-fill from official release_date (NO linear interpolation).
    cal = pd.merge_asof(
        cal.sort_values("date"),
        tufe[["release_date", "tufe_mom", "tufe_yoy"]].sort_values("release_date"),
        left_on="date",
        right_on="release_date",
        direction="backward",
    ).drop(columns=["release_date"])

    return cal, usd_wk, diesel_wk


def load_and_align_macro_features(
    usd_csv: Path = USDTRY_DAILY_CSV,
    diesel_csv: Path = DIESEL_DAILY_CSV,
    tufe_csv: Path = TUFE_MONTHLY_CSV,
    save_weekly: bool = True,
    usd_weekly_csv: Path = USDTRY_WEEKLY_CSV,
    diesel_weekly_csv: Path = DIESEL_WEEKLY_CSV,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
) -> pd.DataFrame:
    daily_usd = pd.read_csv(usd_csv)
    daily_diesel = pd.read_csv(diesel_csv)
    monthly_tufe = pd.read_csv(tufe_csv)

    aligned, usd_wk, diesel_wk = align_macro_daily(
        daily_usd=daily_usd,
        daily_diesel=daily_diesel,
        monthly_tufe=monthly_tufe,
        start_date=start_date,
        end_date=end_date,
    )
    if save_weekly:
        usd_weekly_csv.parent.mkdir(parents=True, exist_ok=True)
        out_usd = usd_wk.copy()
        out_usd["week_date"] = out_usd["week_date"].dt.strftime("%Y-%m-%d")
        out_usd.to_csv(usd_weekly_csv, index=False)

        out_diesel = diesel_wk.copy()
        out_diesel["week_date"] = out_diesel["week_date"].dt.strftime("%Y-%m-%d")
        out_diesel.to_csv(diesel_weekly_csv, index=False)

    return aligned
