"""Real macro data ingestion (USD/TRY, İzmir Motorin, Turkey Monthly TÜFE/HICP).

Never generates synthetic/mock macro numbers. Writes explicit CSV override
templates under data/macro/templates/ for diesel and TÜFE.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from ml.config import (
    DIESEL_DAILY_CSV,
    END_DATE,
    EUROSTAT_HICP_I15_URL,
    EUROSTAT_TEICP000_URL,
    MACRO_HISTORY_START_DATE,
    MACRO_TEMPLATES_DIR,
    OPET_ARCHIVE_URL,
    OPET_BORNOVA_DISTRICT_CODE,
    OPET_BUCA_DISTRICT_CODE,
    OPET_IZMIR_PROVINCE_CODE,
    TUFE_HISTORY_START_MONTH,
    TUFE_MONTHLY_CSV,
    USDTRY_DAILY_CSV,
    YAHOO_USDTRY_URL,
    ensure_directories,
)

logger = logging.getLogger(__name__)


def write_macro_templates(templates_dir: Path = MACRO_TEMPLATES_DIR) -> dict[str, str]:
    """Write exact column-named CSV templates for user-provided macro overrides."""
    templates_dir.mkdir(parents=True, exist_ok=True)
    diesel_tpl = templates_dir / "diesel_template.csv"
    tufe_tpl = templates_dir / "tufe_template.csv"

    # Header-only templates with documented example format in companion README.
    diesel_tpl.write_text("date,diesel_tl_per_liter\n", encoding="utf-8")
    tufe_tpl.write_text("period,release_date,cpi_index,tufe_mom,tufe_yoy\n", encoding="utf-8")
    return {"diesel_template": str(diesel_tpl), "tufe_template": str(tufe_tpl)}


def _tufe_release_date(period_str: str) -> str:
    """TÜİK publishes monthly CPI on the 3rd of the next month (next weekday if weekend)."""
    p = pd.Period(period_str, freq="M")
    next_month_3rd = (p + 1).to_timestamp(how="start") + pd.Timedelta(days=2)
    if next_month_3rd.weekday() == 5:  # Saturday -> Monday
        next_month_3rd += pd.Timedelta(days=2)
    elif next_month_3rd.weekday() == 6:  # Sunday -> Monday
        next_month_3rd += pd.Timedelta(days=1)
    return next_month_3rd.strftime("%Y-%m-%d")


def fetch_usdtry_daily(
    output_csv: Path = USDTRY_DAILY_CSV,
    start_date: str = MACRO_HISTORY_START_DATE,
    end_date: str = END_DATE,
) -> dict[str, Any]:
    """Download real daily USD/TRY close prices from Yahoo Finance (TRY=X)."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    with httpx.Client(timeout=25.0, headers=headers) as client:
        resp = client.get(YAHOO_USDTRY_URL)
        resp.raise_for_status()
        payload = resp.json()

    result = payload["chart"]["result"][0]
    timestamps = result["timestamp"]
    closes = result["indicators"]["quote"][0]["close"]

    rows = []
    for ts, close in zip(timestamps, closes):
        if close is None or not np.isfinite(close) or close <= 0:
            continue
        dt_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        if start_date <= dt_str <= end_date:
            rows.append({"date": dt_str, "usd_try": float(close), "source": "yahoo_finance_TRY=X"})

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Yahoo Finance TRY=X returned no valid observations.")

    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    # Remove single-day Yahoo quote glitches (>35% log jump that reverses next day).
    glitch_removed = 0
    if len(df) >= 3:
        vals = df["usd_try"].to_numpy()
        keep = np.ones(len(vals), dtype=bool)
        for i in range(1, len(vals) - 1):
            r_prev = np.log(vals[i] / vals[i - 1])
            r_next = np.log(vals[i + 1] / vals[i])
            if abs(r_prev) > 0.35 and r_prev * r_next < 0 and abs(np.log(vals[i + 1] / vals[i - 1])) < 0.20:
                keep[i] = False
        glitch_removed = int((~keep).sum())
        df = df.loc[keep].reset_index(drop=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return {
        "source": "yahoo_finance_TRY=X",
        "path": str(output_csv),
        "rows": int(len(df)),
        "min_date": str(df["date"].min()),
        "max_date": str(df["date"].max()),
        "glitch_removed": glitch_removed,
    }


def _extract_opet_diesel_price(prices: list[dict[str, Any]]) -> float | None:
    """Extract Motorin UltraForce (A121) or fallback Motorin EcoForce (A128)."""
    a121 = None
    a128 = None
    for p in prices:
        code = str(p.get("productCode") or "").upper()
        amt = p.get("amount")
        if amt is None:
            continue
        try:
            amt_f = float(amt)
        except (TypeError, ValueError):
            continue
        if amt_f <= 0:
            continue
        if code == "A121":
            a121 = amt_f
        elif code == "A128":
            a128 = amt_f
    return a121 if a121 is not None else a128


def fetch_diesel_daily(
    output_csv: Path = DIESEL_DAILY_CSV,
    override_csv: Path | None = None,
    start_year: int = 2015,
    end_year: int = 2026,
) -> dict[str, Any]:
    """Load user override CSV or download real İzmir Motorin pump prices from Opet Archive API."""
    if override_csv is not None and Path(override_csv).exists():
        df = pd.read_csv(override_csv)
        required = {"date", "diesel_tl_per_liter"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Diesel override CSV missing columns: {sorted(missing)}")
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["diesel_tl_per_liter"] = pd.to_numeric(df["diesel_tl_per_liter"], errors="coerce")
        df = df.dropna(subset=["date", "diesel_tl_per_liter"])
        df = df.loc[df["diesel_tl_per_liter"] > 0].drop_duplicates(subset=["date"], keep="last")
        df = df.sort_values("date").reset_index(drop=True)
        df["province"] = "USER_OVERRIDE"
        df["district"] = "USER_OVERRIDE"
        df["source"] = f"override:{Path(override_csv).name}"
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        return {
            "source": f"override:{override_csv}",
            "path": str(output_csv),
            "rows": int(len(df)),
            "min_date": str(df["date"].min()),
            "max_date": str(df["date"].max()),
        }

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    chosen_district = OPET_BUCA_DISTRICT_CODE
    chosen_district_name = "BUCA"
    raw_rows: dict[str, float] = {}

    with httpx.Client(timeout=25.0, headers=headers) as client:
        # Check if Buca returns data for 2016; fallback to Bornova if empty.
        test_resp = client.get(
            OPET_ARCHIVE_URL,
            params={
                "ProvinceCode": OPET_IZMIR_PROVINCE_CODE,
                "DistrictCode": OPET_BUCA_DISTRICT_CODE,
                "StartDate": "2016-01-01",
                "EndDate": "2016-12-31",
                "IncludeAllProducts": "true",
            },
        )
        if test_resp.status_code != 200 or not test_resp.json():
            chosen_district = OPET_BORNOVA_DISTRICT_CODE
            chosen_district_name = "BORNOVA"

        for year in range(start_year, end_year + 1):
            resp = client.get(
                OPET_ARCHIVE_URL,
                params={
                    "ProvinceCode": OPET_IZMIR_PROVINCE_CODE,
                    "DistrictCode": chosen_district,
                    "StartDate": f"{year}-01-01",
                    "EndDate": f"{year}-12-31",
                    "IncludeAllProducts": "true",
                },
            )
            resp.raise_for_status()
            days_data = resp.json() or []
            for day_obj in days_data:
                day_raw = str(day_obj.get("day") or "")
                if len(day_raw) < 10:
                    continue
                d_str = day_raw[:10]
                price = _extract_opet_diesel_price(day_obj.get("prices") or [])
                if price is not None and price > 0:
                    raw_rows[d_str] = price

    if not raw_rows:
        raise RuntimeError(
            "Opet archive API returned no diesel prices. Use data/macro/templates/diesel_template.csv."
        )

    change_df = (
        pd.DataFrame(sorted(raw_rows.items()), columns=["date", "diesel_tl_per_liter"])
        .assign(date=lambda x: pd.to_datetime(x["date"]))
        .sort_values("date")
    )
    # Pump prices remain legally in effect on intermediate days until the next change.
    cal = pd.date_range(start=change_df["date"].min(), end=pd.Timestamp(END_DATE), freq="D")
    daily_df = (
        change_df.set_index("date")
        .reindex(cal)
        .ffill()
        .reset_index()
        .rename(columns={"index": "date"})
    )
    daily_df["date"] = daily_df["date"].dt.strftime("%Y-%m-%d")
    daily_df["province"] = "İZMİR"
    daily_df["district"] = chosen_district_name
    daily_df["source"] = f"opet_archive_api_A121_{chosen_district}"

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    daily_df.to_csv(output_csv, index=False)
    return {
        "source": f"opet_archive_api_A121_{chosen_district}",
        "district": chosen_district_name,
        "price_change_events": int(len(change_df)),
        "path": str(output_csv),
        "rows": int(len(daily_df)),
        "min_date": str(daily_df["date"].min()),
        "max_date": str(daily_df["date"].max()),
    }


def _parse_eurostat_time_series(payload: dict[str, Any], unit_filter: str | None = None) -> dict[str, float]:
    """Decode Eurostat JSON-stat flat value dictionary into {YYYY-MM: float}."""
    dims = payload["id"]
    sizes = payload["size"]
    dim_indices = {d: payload["dimension"][d]["category"]["index"] for d in dims}
    values = payload["value"]

    strides = [1] * len(dims)
    for k in range(len(dims) - 2, -1, -1):
        strides[k] = strides[k + 1] * sizes[k + 1]

    fixed_offset = 0
    for k, d in enumerate(dims):
        if d == "time":
            time_k = k
            continue
        if d == "unit" and unit_filter is not None:
            fixed_offset += dim_indices[d][unit_filter] * strides[k]
        else:
            if sizes[k] != 1:
                raise ValueError(f"Expected singleton Eurostat dim '{d}', got size {sizes[k]}")
            idx_val = next(iter(dim_indices[d].values()))
            fixed_offset += idx_val * strides[k]

    out: dict[str, float] = {}
    for period_key, t_idx in dim_indices["time"].items():
        flat_idx = str(fixed_offset + t_idx * strides[time_k])
        if flat_idx in values and values[flat_idx] is not None:
            out[period_key] = float(values[flat_idx])
    return out


def fetch_tufe_monthly(
    output_csv: Path = TUFE_MONTHLY_CSV,
    override_csv: Path | None = None,
    start_month: str = TUFE_HISTORY_START_MONTH,
) -> dict[str, Any]:
    """Load user override CSV or download Turkey monthly CPI (HICP) from Eurostat API."""
    if override_csv is not None and Path(override_csv).exists():
        df = pd.read_csv(override_csv)
        required = {"period", "release_date", "tufe_mom", "tufe_yoy"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"TÜFE override CSV missing columns: {sorted(missing)}")
        df = df.sort_values("period").reset_index(drop=True)
        df["source"] = f"override:{Path(override_csv).name}"
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        return {
            "source": f"override:{override_csv}",
            "path": str(output_csv),
            "rows": int(len(df)),
            "min_period": str(df["period"].min()),
            "max_period": str(df["period"].max()),
        }

    with httpx.Client(timeout=25.0, headers={"User-Agent": "HalVizyon/1.0"}) as client:
        r_i15 = client.get(EUROSTAT_HICP_I15_URL)
        r_i15.raise_for_status()
        i15_map = _parse_eurostat_time_series(r_i15.json(), unit_filter="I15")

        r_2026 = client.get(EUROSTAT_TEICP000_URL)
        r_2026.raise_for_status()
        te_payload = r_2026.json()
        i25_map = _parse_eurostat_time_series(te_payload, unit_filter="I25")
        pch_m1_map = _parse_eurostat_time_series(te_payload, unit_filter="PCH_M1")
        pch_m12_map = _parse_eurostat_time_series(te_payload, unit_filter="PCH_M12")

    overlap_period = "2025-12"
    if overlap_period not in i15_map or overlap_period not in i25_map:
        raise RuntimeError(
            f"Eurostat HICP I15/I25 missing required overlap period {overlap_period} for chain-linking."
        )

    link_factor = i15_map[overlap_period] / i25_map[overlap_period]
    chained: dict[str, tuple[float, str]] = {}
    for p, val in i15_map.items():
        if p >= start_month:
            chained[p] = (val, "eurostat_prc_hicp_midx_I15")
    for p, val in i25_map.items():
        if p > overlap_period:
            chained[p] = (val * link_factor, "eurostat_teicp000_I25_linked_2025_12")

    rows = [
        {"period": p, "cpi_index": v, "source": src}
        for p, (v, src) in sorted(chained.items())
    ]
    df = pd.DataFrame(rows)
    df["tufe_mom"] = df["cpi_index"] / df["cpi_index"].shift(1) - 1.0
    df["tufe_yoy"] = df["cpi_index"] / df["cpi_index"].shift(12) - 1.0
    df["release_date"] = df["period"].apply(_tufe_release_date)

    # Cross-check chained MoM/YoY against Eurostat official PCH_M1 / PCH_M12 on 2026 months.
    max_mom_diff = 0.0
    max_yoy_diff = 0.0
    for idx, row in df.iterrows():
        p = row["period"]
        if p > overlap_period and p in pch_m1_map and pd.notna(row["tufe_mom"]):
            max_mom_diff = max(max_mom_diff, abs(row["tufe_mom"] - pch_m1_map[p] / 100.0))
        if p > overlap_period and p in pch_m12_map and pd.notna(row["tufe_yoy"]):
            max_yoy_diff = max(max_yoy_diff, abs(row["tufe_yoy"] - pch_m12_map[p] / 100.0))

    df = df[["period", "release_date", "cpi_index", "tufe_mom", "tufe_yoy", "source"]]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    return {
        "source": "eurostat_TURKSTAT_HICP_I15_chained_I25",
        "path": str(output_csv),
        "rows": int(len(df)),
        "min_period": str(df["period"].min()),
        "max_period": str(df["period"].max()),
        "chain_overlap": overlap_period,
        "link_factor": round(link_factor, 6),
        "max_2026_mom_diff_vs_pch_m1": round(max_mom_diff, 5),
        "max_2026_yoy_diff_vs_pch_m12": round(max_yoy_diff, 5),
        "note": (
            "2026-12 TÜFE is not yet released as of 2027-01-01 (scheduled Jan 4, 2027); "
            "2026-11 value covers Dec 2026 via release_date forward-fill."
        ),
    }


def fetch_all_macro(
    diesel_csv: Path | None = None,
    tufe_csv: Path | None = None,
) -> dict[str, Any]:
    ensure_directories()
    templates = write_macro_templates()
    report: dict[str, Any] = {"templates": templates, "status": {}}

    for key, fn in (
        ("usdtry", lambda: fetch_usdtry_daily()),
        ("diesel", lambda: fetch_diesel_daily(override_csv=diesel_csv)),
        ("tufe", lambda: fetch_tufe_monthly(override_csv=tufe_csv)),
    ):
        try:
            report["status"][key] = {"ok": True, **fn()}
        except Exception as exc:
            logger.error("Macro source '%s' failed: %s", key, exc)
            report["status"][key] = {"ok": False, "error": str(exc)}

    return report
