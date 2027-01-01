"""Rule 2 cleaning pipeline for İzmir Hal daily wholesale price observations.

Audit flags tracked for every record:
- flag_stale_echo: bulletin date differs from API query date (duplicate holiday echo)
- flag_nonpositive: average, min, or max price is NaN or <= 0
- flag_min_gt_max: asgari_ucret > azami_ucret
- flag_mean_out_of_bounds: ortalama_ucret outside [asgari_ucret, azami_ucret]
- flag_unit_typo: minority unit (<30 rows and dominant unit >=85%) for same mal_id
- flag_single_day_spike: isolated 1-day V-spike that reverses immediately
- flag_causal_extreme: >=4x jump relative to trailing 14-obs median (gap <= 7 days)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.config import (
    CLEANED_HAL_PARQUET,
    CLEANING_AUDIT_JSON,
    END_DATE,
    RAW_HAL_PARQUET,
    START_DATE,
)

_WHITESPACE_RE = re.compile(r"\s+")

_CATEGORY_BY_TIP_ID = {
    1: "SEBZE",
    2: "MEYVE",
    3: "İTHAL",
}


def _normalize_name(val: Any) -> str:
    if pd.isna(val):
        return "UNKNOWN"
    return _WHITESPACE_RE.sub(" ", str(val).strip()).upper()


def _normalize_category(tip_id: Any, tip_adi: Any) -> str:
    if pd.notna(tip_id):
        try:
            mapped = _CATEGORY_BY_TIP_ID.get(int(tip_id))
            if mapped:
                return mapped
        except (TypeError, ValueError):
            pass
    text = _normalize_name(tip_adi)
    if "SEBZE" in text:
        return "SEBZE"
    if "MEYVE" in text:
        return "MEYVE"
    if "İTHAL" in text or "ITHAL" in text:
        return "İTHAL"
    return "OTHER"


def _detect_single_day_v_spikes(
    dates_ns: np.ndarray,
    prices: np.ndarray,
    passes: int = 2,
    jump_up_ratio: float = 2.3,
    revert_ratio: float = 1.9,
    neighbor_close_ratio: float = 1.40,
    max_gap_days: int = 10,
) -> np.ndarray:
    """Detect isolated single-day V-spikes inside one sorted price series."""
    n = len(prices)
    flagged = np.zeros(n, dtype=bool)
    if n < 3:
        return flagged

    ln_jump = np.log(jump_up_ratio)
    ln_revert = np.log(revert_ratio)
    ln_close = np.log(neighbor_close_ratio)
    max_gap_ns = np.int64(max_gap_days) * np.int64(86_400_000_000_000)

    for _ in range(passes):
        active_idx = np.flatnonzero(~flagged)
        if len(active_idx) < 3:
            break
        newly_flagged = False
        for k in range(1, len(active_idx) - 1):
            i_prev = active_idx[k - 1]
            i_curr = active_idx[k]
            i_next = active_idx[k + 1]

            gap_prev = dates_ns[i_curr] - dates_ns[i_prev]
            gap_next = dates_ns[i_next] - dates_ns[i_curr]
            if gap_prev <= 0 or gap_next <= 0 or gap_prev > max_gap_ns or gap_next > max_gap_ns:
                continue

            p_prev = prices[i_prev]
            p_curr = prices[i_curr]
            p_next = prices[i_next]
            r_prev = np.log(p_curr / p_prev)
            r_next = np.log(p_next / p_curr)
            r_span = np.log(p_next / p_prev)

            if (
                abs(r_prev) > ln_jump
                and (r_prev * r_next) < 0.0
                and abs(r_next) > ln_revert
                and abs(r_span) < ln_close
            ):
                flagged[i_curr] = True
                newly_flagged = True
        if not newly_flagged:
            break
    return flagged


def _detect_causal_extremes(
    dates_ns: np.ndarray,
    prices: np.ndarray,
    already_flagged: np.ndarray,
    extreme_ratio: float = 4.0,
    window_obs: int = 14,
    max_window_days: int = 30,
    max_gap_days: int = 7,
) -> np.ndarray:
    """Flag instantaneous >=4x jumps relative to trailing 14-obs median (within 30d)."""
    n = len(prices)
    flagged = np.zeros(n, dtype=bool)
    active_idx = np.flatnonzero(~already_flagged)
    if len(active_idx) < 5:
        return flagged

    ln_extreme = np.log(extreme_ratio)
    max_gap_ns = np.int64(max_gap_days) * np.int64(86_400_000_000_000)
    max_win_ns = np.int64(max_window_days) * np.int64(86_400_000_000_000)

    # Maintain causal buffer of recent unflagged valid observations
    hist_dates: list[int] = []
    hist_prices: list[float] = []

    for i_curr in active_idx:
        t_curr = int(dates_ns[i_curr])
        p_curr = float(prices[i_curr])

        # Trim history to max_window_days and window_obs
        while hist_dates and (t_curr - hist_dates[0] > max_win_ns or len(hist_dates) > window_obs):
            hist_dates.pop(0)
            hist_prices.pop(0)

        is_extreme = False
        if len(hist_prices) >= 5 and (t_curr - hist_dates[-1]) <= max_gap_ns:
            med = float(np.median(hist_prices))
            if med > 0 and abs(np.log(p_curr / med)) > ln_extreme:
                is_extreme = True

        if is_extreme:
            flagged[i_curr] = True
        else:
            hist_dates.append(t_curr)
            hist_prices.append(p_curr)

    return flagged


def clean_hal_dataframe(
    raw_df: pd.DataFrame,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw İzmir Hal dataframe and return (cleaned_with_flags, audit_dict)."""
    df = raw_df.copy()
    initial_rows = int(len(df))

    df["query_date"] = pd.to_datetime(df["query_date"], errors="coerce")
    df["bulten_date"] = pd.to_datetime(df["bulten_date"], errors="coerce").fillna(df["query_date"])
    df["date"] = df["bulten_date"].dt.normalize()
    df["flag_stale_echo"] = df["bulten_date"].dt.normalize() != df["query_date"].dt.normalize()

    # Strictly filter to requested bulletin date window.
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    in_range_mask = df["date"].notna() & (df["date"] >= start_ts) & (df["date"] <= end_ts)
    dropped_out_of_range = int((~in_range_mask).sum())
    df = df.loc[in_range_mask].copy()

    # Text / unit / category normalization.
    df["mal_id"] = pd.to_numeric(df["mal_id"], errors="coerce")
    df = df.loc[df["mal_id"].notna()].copy()
    df["mal_id"] = df["mal_id"].astype("int64")
    df["birim"] = df["birim"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    df["mal_adi_norm"] = df["mal_adi"].apply(_normalize_name)
    df["category_raw"] = [
        _normalize_category(tid, tname)
        for tid, tname in zip(df["mal_tip_id"], df["mal_tip_adi"])
    ]

    # Assign canonical latest product name & category per mal_id.
    latest_meta = (
        df.sort_values("date")
        .groupby("mal_id", as_index=False)
        .last()[["mal_id", "mal_adi_norm", "category_raw"]]
        .rename(columns={"mal_adi_norm": "mal_adi_canonical", "category_raw": "category"})
    )
    df = df.merge(latest_meta, on="mal_id", how="left")
    df["series_id"] = df["mal_id"].astype(str) + "_" + df["birim"].astype(str)

    # Deduplicate on (date, mal_id, birim), preferring non-stale rows.
    pre_dedup = len(df)
    df = df.sort_values(["date", "mal_id", "birim", "flag_stale_echo"]).drop_duplicates(
        subset=["date", "mal_id", "birim"], keep="first"
    )
    dedup_removed = int(pre_dedup - len(df))

    for col in ("asgari_ucret", "azami_ucret", "ortalama_ucret"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    # Price validity flags.
    df["flag_nonpositive"] = (
        df["ortalama_ucret"].isna()
        | df["asgari_ucret"].isna()
        | df["azami_ucret"].isna()
        | (df["ortalama_ucret"] <= 0.0)
        | (df["asgari_ucret"] <= 0.0)
        | (df["azami_ucret"] <= 0.0)
    )
    df["flag_min_gt_max"] = (
        (~df["flag_nonpositive"]) & (df["asgari_ucret"] > df["azami_ucret"] + 1e-9)
    )
    df["flag_mean_out_of_bounds"] = (
        (~df["flag_nonpositive"])
        & (~df["flag_min_gt_max"])
        & (
            (df["ortalama_ucret"] < df["asgari_ucret"] - 1e-6)
            | (df["ortalama_ucret"] > df["azami_ucret"] + 1e-6)
        )
    )

    basic_valid = (~df["flag_nonpositive"]) & (~df["flag_min_gt_max"]) & (~df["flag_mean_out_of_bounds"])

    # Unit typo detection across valid rows per mal_id.
    unit_counts = (
        df.loc[basic_valid]
        .groupby(["mal_id", "birim"], as_index=False)
        .size()
        .rename(columns={"size": "unit_rows"})
    )
    totals = unit_counts.groupby("mal_id")["unit_rows"].transform("sum")
    max_unit = unit_counts.groupby("mal_id")["unit_rows"].transform("max")
    unit_counts["dominant_share"] = max_unit / np.maximum(totals, 1)
    unit_counts["is_minority_typo"] = (
        (unit_counts["dominant_share"] >= 0.85) & (unit_counts["unit_rows"] < 30)
    )
    typo_pairs = set(
        zip(
            unit_counts.loc[unit_counts["is_minority_typo"], "mal_id"],
            unit_counts.loc[unit_counts["is_minority_typo"], "birim"],
        )
    )
    df["flag_unit_typo"] = [
        (mid, u) in typo_pairs for mid, u in zip(df["mal_id"], df["birim"])
    ]

    # Single-day spike & causal extreme detection inside each sorted series_id.
    df = df.sort_values(["series_id", "date"]).reset_index(drop=True)
    flag_spike = np.zeros(len(df), dtype=bool)
    flag_extreme = np.zeros(len(df), dtype=bool)

    basic_valid = (
        (~df["flag_nonpositive"])
        & (~df["flag_min_gt_max"])
        & (~df["flag_mean_out_of_bounds"])
    )
    eligible_mask = basic_valid & (~df["flag_unit_typo"])
    eligible_idx_all = df.index[eligible_mask]
    for _, grp_idx in df.loc[eligible_idx_all].groupby("series_id", sort=False).groups.items():
        pos = np.asarray(grp_idx, dtype=np.int64)
        d_ns = df["date"].to_numpy()[pos].astype("datetime64[ns]").astype(np.int64)
        p_vals = df["ortalama_ucret"].to_numpy()[pos]

        s_flags = _detect_single_day_v_spikes(d_ns, p_vals)
        e_flags = _detect_causal_extremes(d_ns, p_vals, already_flagged=s_flags)
        flag_spike[pos] = s_flags
        flag_extreme[pos] = e_flags

    df["flag_single_day_spike"] = flag_spike
    df["flag_causal_extreme"] = flag_extreme

    df["is_clean"] = (
        basic_valid
        & (~df["flag_unit_typo"])
        & (~df["flag_single_day_spike"])
        & (~df["flag_causal_extreme"])
        & df["category"].isin(["SEBZE", "MEYVE", "İTHAL"])
    )

    clean_df = df.loc[df["is_clean"]]
    latest_date = clean_df["date"].max() if not clean_df.empty else None
    latest_cat_counts = (
        clean_df.loc[clean_df["date"] == latest_date, "category"].value_counts().to_dict()
        if latest_date is not None
        else {}
    )
    unit_breakdown_clean = clean_df["birim"].value_counts().to_dict()
    cat_breakdown_clean = clean_df["category"].value_counts().to_dict()

    # Check multi-unit products (legitimate distinct series_id).
    multi_unit_products = int(
        (clean_df.groupby("mal_id")["birim"].nunique() > 1).sum()
    )

    audit: dict[str, Any] = {
        "raw_rows": initial_rows,
        "dropped_out_of_range": dropped_out_of_range,
        "stale_echo_rows_flagged": int(df["flag_stale_echo"].sum()),
        "duplicates_removed_same_date_mal_birim": dedup_removed,
        "rows_after_dedup": int(len(df)),
        "flag_counts": {
            "flag_nonpositive": int(df["flag_nonpositive"].sum()),
            "flag_min_gt_max": int(df["flag_min_gt_max"].sum()),
            "flag_mean_out_of_bounds": int(df["flag_mean_out_of_bounds"].sum()),
            "flag_unit_typo": int(df["flag_unit_typo"].sum()),
            "flag_single_day_spike": int(df["flag_single_day_spike"].sum()),
            "flag_causal_extreme": int(df["flag_causal_extreme"].sum()),
        },
        "clean_rows": int(len(clean_df)),
        "removed_by_cleaning": int(len(df) - len(clean_df)),
        "retention_rate_pct": round(100.0 * len(clean_df) / max(len(df), 1), 3),
        "clean_min_date": clean_df["date"].min().strftime("%Y-%m-%d") if not clean_df.empty else None,
        "clean_max_date": latest_date.strftime("%Y-%m-%d") if latest_date is not None else None,
        "clean_unique_days": int(clean_df["date"].nunique()),
        "clean_unique_series_all_time": int(clean_df["series_id"].nunique()),
        "clean_unique_mal_id_all_time": int(clean_df["mal_id"].nunique()),
        "multi_unit_products_kept_separate": multi_unit_products,
        "unit_breakdown_clean": {str(k): int(v) for k, v in unit_breakdown_clean.items()},
        "category_breakdown_clean": {str(k): int(v) for k, v in cat_breakdown_clean.items()},
        "latest_day": latest_date.strftime("%Y-%m-%d") if latest_date is not None else None,
        "latest_day_product_count": int(clean_df.loc[clean_df["date"] == latest_date, "series_id"].nunique()) if latest_date is not None else 0,
        "latest_day_category_counts": {str(k): int(v) for k, v in latest_cat_counts.items()},
    }

    keep_cols = [
        "date",
        "series_id",
        "mal_id",
        "mal_adi_canonical",
        "category",
        "birim",
        "asgari_ucret",
        "azami_ucret",
        "ortalama_ucret",
        "flag_stale_echo",
        "flag_nonpositive",
        "flag_min_gt_max",
        "flag_mean_out_of_bounds",
        "flag_unit_typo",
        "flag_single_day_spike",
        "flag_causal_extreme",
        "is_clean",
    ]
    out_df = df[keep_cols].rename(columns={"mal_adi_canonical": "mal_adi"}).reset_index(drop=True)
    return out_df, audit


def run_cleaning_pipeline(
    raw_parquet: Path = RAW_HAL_PARQUET,
    cleaned_parquet: Path = CLEANED_HAL_PARQUET,
    audit_json: Path = CLEANING_AUDIT_JSON,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw_df = pd.read_parquet(raw_parquet)
    cleaned_df, audit = clean_hal_dataframe(raw_df)
    cleaned_parquet.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_parquet(cleaned_parquet, index=False, compression="snappy")
    audit_json.parent.mkdir(parents=True, exist_ok=True)
    audit_json.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return cleaned_df, audit
