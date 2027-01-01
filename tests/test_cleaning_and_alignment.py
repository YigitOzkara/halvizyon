"""Unit tests for Rule 2 cleaning and Rule 3 zero-leakage macro alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.cleaning.hal_cleaner import clean_hal_dataframe
from ml.features.macro_align import align_macro_daily


def _make_base_hal_rows() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=35, freq="D")
    rows = []
    for d in dates:
        ds = d.strftime("%Y-%m-%d")
        rows.append(
            {
                "query_date": ds,
                "bulten_date": ds,
                "mal_id": 100,
                "mal_adi": "DOMATES  SERA",
                "mal_tip_id": 1,
                "mal_tip_adi": "SEBZE",
                "birim": "KG",
                "asgari_ucret": 20.0,
                "azami_ucret": 40.0,
                "ortalama_ucret": 30.0,
                "hal_turu": 1,
            }
        )
    return pd.DataFrame(rows)


def test_cleaning_filters_invalid_prices_units_and_spikes():
    df = _make_base_hal_rows()
    # Non-positive price
    df.loc[2, "ortalama_ucret"] = 0.0
    # asgari > azami
    df.loc[4, "asgari_ucret"] = 50.0
    df.loc[4, "azami_ucret"] = 40.0
    # Single-day 5x V-spike
    df.loc[15, ["asgari_ucret", "azami_ucret", "ortalama_ucret"]] = [120.0, 180.0, 150.0]
    # Single stray minority unit typo (KASA on a KG product)
    typo_row = df.iloc[20].copy()
    typo_row["birim"] = "KASA"
    typo_row["asgari_ucret"] = 200.0
    typo_row["azami_ucret"] = 300.0
    typo_row["ortalama_ucret"] = 250.0
    # Stale holiday echo
    stale_row = df.iloc[25].copy()
    stale_row["query_date"] = "2025-01-27"
    stale_row["bulten_date"] = "2025-01-26"

    df = pd.concat([df, pd.DataFrame([typo_row, stale_row])], ignore_index=True)

    cleaned, audit = clean_hal_dataframe(df, start_date="2025-01-01", end_date="2025-02-10")

    assert audit["flag_counts"]["flag_nonpositive"] >= 1
    assert audit["flag_counts"]["flag_min_gt_max"] >= 1
    assert audit["flag_counts"]["flag_unit_typo"] == 1
    assert audit["flag_counts"]["flag_single_day_spike"] == 1
    assert audit["duplicates_removed_same_date_mal_birim"] == 1

    clean_only = cleaned.loc[cleaned["is_clean"]]
    assert (clean_only["birim"] == "KG").all()
    assert (clean_only["ortalama_ucret"] == 30.0).all()
    assert (clean_only["mal_adi"] == "DOMATES SERA").all()


def test_macro_alignment_shift1_and_release_date_ffill_no_interpolation():
    dates = pd.date_range("2025-01-01", "2025-05-31", freq="D")
    # Constant USD=10 until 2025-04-28 (Monday), then jumps to 20.
    usd = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "usd_try": np.where(dates >= "2025-04-28", 20.0, 10.0),
        }
    )
    diesel = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "diesel_tl_per_liter": 40.0,
        }
    )
    tufe = pd.DataFrame(
        {
            "period": ["2025-02", "2025-03"],
            "release_date": ["2025-03-03", "2025-04-03"],
            "tufe_mom": [0.02, 0.05],
            "tufe_yoy": [0.35, 0.38],
        }
    )

    aligned, _, _ = align_macro_daily(
        daily_usd=usd,
        daily_diesel=diesel,
        monthly_tufe=tufe,
        start_date="2025-04-01",
        end_date="2025-05-10",
    )

    # During week of 2025-04-28..2025-05-04, shift(1) must hide the jump to 20!
    same_week = aligned.loc[(aligned["date"] >= "2025-04-28") & (aligned["date"] <= "2025-05-04")]
    assert np.allclose(same_week["usd_ret_1w"], 0.0, atol=1e-9)

    # Starting next Monday 2025-05-05, the completed prior week jump becomes visible.
    next_week = aligned.loc[aligned["date"] == "2025-05-05"]
    assert np.isclose(next_week["usd_ret_1w"].iloc[0], np.log(2.0), atol=1e-6)

    # TÜFE must be stepwise ffill from release_date (NO linear interpolation!).
    assert np.isclose(aligned.loc[aligned["date"] == "2025-04-02", "tufe_mom"].iloc[0], 0.02)
    assert np.isclose(aligned.loc[aligned["date"] == "2025-04-03", "tufe_mom"].iloc[0], 0.05)
    assert np.isclose(aligned.loc[aligned["date"] == "2025-05-10", "tufe_mom"].iloc[0], 0.05)
