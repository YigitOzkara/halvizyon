"""Resumable and idempotent async downloader for İzmir Hal daily prices API."""

from __future__ import annotations

import asyncio
import json
import logging
import random
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from ml.config import (
    END_DATE,
    IZMIR_HAL_API_BASE,
    RAW_HAL_DIR,
    RAW_HAL_PARQUET,
    START_DATE,
    ensure_directories,
)

logger = logging.getLogger(__name__)


def _date_range(start_str: str, end_str: str) -> list[str]:
    start = date.fromisoformat(start_str)
    end = date.fromisoformat(end_str)
    days = (end - start).days + 1
    return [(start + timedelta(days=i)).isoformat() for i in range(days)]


def _year_jsonl_path(hal_dir: Path, year: int) -> Path:
    return hal_dir / f"izmir_hal_{year}.jsonl"


def _load_completed_dates(hal_dir: Path) -> dict[int, dict[str, dict[str, Any]]]:
    """Scan yearly JSONL files and return valid completed records grouped by year."""
    by_year: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for path in sorted(hal_dir.glob("izmir_hal_*.jsonl")):
        try:
            year = int(path.stem.split("_")[-1])
        except ValueError:
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                qdate = rec.get("query_date")
                status = rec.get("http_status")
                if isinstance(qdate, str) and status in (200, 204):
                    by_year[year][qdate] = rec
    return by_year


def _atomic_write_year_jsonl(path: Path, records: dict[str, dict[str, Any]]) -> None:
    tmp_path = path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for qdate in sorted(records.keys()):
            fh.write(json.dumps(records[qdate], ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def verify_izmir_hal_endpoint(
    probe_date: str = "2026-12-31",
    timeout: float = 20.0,
    max_retries: int = 6,
) -> dict[str, Any]:
    """Perform a live HTTP check against the official İzmir Hal endpoint with retry."""
    import time

    url = f"{IZMIR_HAL_API_BASE}/{probe_date}"
    last_exc: Exception | None = None
    with httpx.Client(timeout=timeout, headers={"User-Agent": "HalVizyon/1.0"}) as client:
        for attempt in range(max_retries):
            try:
                resp = client.get(url)
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"İzmir Hal API probe failed for {probe_date}: HTTP {resp.status_code}"
                    )
                payload = resp.json()
                items = payload.get("HalFiyatListesi") or []
                return {
                    "url": url,
                    "http_status": resp.status_code,
                    "bulten_tarihi": payload.get("BultenTarihi"),
                    "item_count": len(items),
                    "sample_item": items[0] if items else None,
                }
            except (httpx.RequestError, httpx.TimeoutException) as exc:
                last_exc = exc
                sleep_s = min(10.0, 0.8 * (2 ** attempt)) + random.uniform(0.1, 0.5)
                logger.warning("Probe attempt %d failed (%r), retrying in %.1fs", attempt + 1, exc, sleep_s)
                time.sleep(sleep_s)
    raise RuntimeError(f"İzmir Hal API probe failed after {max_retries} retries: {last_exc!r}")


async def _fetch_single_date(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    qdate: str,
    max_retries: int = 6,
) -> dict[str, Any]:
    url = f"{IZMIR_HAL_API_BASE}/{qdate}"
    last_exc: Exception | None = None
    last_status: int | None = None

    for attempt in range(max_retries):
        async with sem:
            try:
                resp = await client.get(url)
                last_status = resp.status_code
                if resp.status_code == 204:
                    return {
                        "query_date": qdate,
                        "http_status": 204,
                        "bulten_tarihi": None,
                        "items": [],
                    }
                if resp.status_code == 200:
                    text = resp.text.strip()
                    if not text:
                        return {
                            "query_date": qdate,
                            "http_status": 204,
                            "bulten_tarihi": None,
                            "items": [],
                        }
                    payload = json.loads(text)
                    items = payload.get("HalFiyatListesi") or []
                    return {
                        "query_date": qdate,
                        "http_status": 200,
                        "bulten_tarihi": payload.get("BultenTarihi"),
                        "items": items,
                    }
                if resp.status_code in (429, 500, 502, 503, 504):
                    pass
                else:
                    raise RuntimeError(f"Unexpected HTTP {resp.status_code} for {url}")
            except (httpx.RequestError, httpx.TimeoutException, json.JSONDecodeError) as exc:
                last_exc = exc

        backoff = min(12.0, 0.5 * (2 ** attempt)) + random.uniform(0.05, 0.4)
        await asyncio.sleep(backoff)

    raise RuntimeError(
        f"Failed fetching {qdate} after {max_retries} retries "
        f"(last_status={last_status}, last_exc={last_exc!r})"
    )


async def _download_missing_dates(
    missing_by_year: dict[int, list[str]],
    hal_dir: Path,
    existing_by_year: dict[int, dict[str, dict[str, Any]]],
    concurrency: int = 8,
    probe_date: str = "2026-12-31",
) -> dict[str, int]:
    limits = httpx.Limits(max_connections=10, max_keepalive_connections=10)
    timeout = httpx.Timeout(25.0, connect=10.0)
    sem = asyncio.Semaphore(concurrency)

    fetched_200 = 0
    fetched_204 = 0
    failed_dates: list[str] = []

    async with httpx.AsyncClient(
        timeout=timeout,
        limits=limits,
        headers={"User-Agent": "HalVizyon/1.0"},
    ) as client:
        # Warm-up request with retry to establish DNS + TCP/TLS keep-alive pool on Windows.
        warmup_rec = await _fetch_single_date(client, sem, probe_date, max_retries=6)
        if warmup_rec["http_status"] != 200:
            raise RuntimeError(
                f"Warm-up probe failed for {probe_date}: HTTP {warmup_rec['http_status']}"
            )
        logger.info("Warm-up HTTP 200 OK for %s (%d items)", probe_date, len(warmup_rec["items"]))

        for year in sorted(missing_by_year.keys()):
            dates = missing_by_year[year]
            if not dates:
                continue
            path = _year_jsonl_path(hal_dir, year)
            year_records = existing_by_year[year]
            logger.info("Fetching year %d: %d missing dates", year, len(dates))

            # Process in chunks of 50 to flush progress safely.
            chunk_size = 50
            year_fetched = 0
            for i in range(0, len(dates), chunk_size):
                chunk = dates[i : i + chunk_size]
                tasks = [
                    asyncio.create_task(_fetch_single_date(client, sem, d))
                    for d in chunk
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                new_lines: list[dict[str, Any]] = []
                for qdate, res in zip(chunk, results):
                    if isinstance(res, Exception):
                        logger.error("Error on %s: %s", qdate, res)
                        failed_dates.append(qdate)
                    else:
                        year_records[qdate] = res
                        new_lines.append(res)
                        year_fetched += 1
                        if res["http_status"] == 200:
                            fetched_200 += 1
                        else:
                            fetched_204 += 1

                if new_lines:
                    with path.open("a", encoding="utf-8") as fh:
                        for rec in new_lines:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

            # Deduplicate and sort atomically at end of year.
            _atomic_write_year_jsonl(path, year_records)
            logger.info(
                "Year %d complete: %d fetched now, %d total saved",
                year,
                year_fetched,
                len(year_records),
            )

    if failed_dates:
        raise RuntimeError(
            f"{len(failed_dates)} dates failed permanently (re-run to resume): {failed_dates[:10]}"
        )

    return {"fetched_200": fetched_200, "fetched_204": fetched_204}


def consolidate_hal_parquet(
    hal_dir: Path = RAW_HAL_DIR,
    output_parquet: Path = RAW_HAL_PARQUET,
) -> dict[str, Any]:
    """Read all yearly JSONL files and write a typed consolidated Parquet file."""
    rows: list[dict[str, Any]] = []
    days_200 = 0
    days_204 = 0
    seen_dates: set[str] = set()

    for path in sorted(hal_dir.glob("izmir_hal_*.jsonl")):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                qdate = rec["query_date"]
                if qdate in seen_dates:
                    continue
                seen_dates.add(qdate)
                status = rec["http_status"]
                if status == 204:
                    days_204 += 1
                    continue
                days_200 += 1
                bulten_raw = rec.get("bulten_tarihi")
                bulten_date = bulten_raw[:10] if isinstance(bulten_raw, str) and len(bulten_raw) >= 10 else qdate
                for item in rec.get("items") or []:
                    rows.append(
                        {
                            "query_date": qdate,
                            "bulten_date": bulten_date,
                            "mal_id": item.get("MalId"),
                            "mal_adi": item.get("MalAdi"),
                            "mal_tip_id": item.get("MalTipId"),
                            "mal_tip_adi": item.get("MalTipAdi"),
                            "birim": item.get("Birim"),
                            "asgari_ucret": item.get("AsgariUcret"),
                            "azami_ucret": item.get("AzamiUcret"),
                            "ortalama_ucret": item.get("OrtalamaUcret"),
                            "hal_turu": item.get("HalTuru"),
                        }
                    )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No HTTP 200 İzmir Hal records found to consolidate.")

    df["mal_id"] = pd.to_numeric(df["mal_id"], errors="coerce").astype("Int64")
    df["mal_tip_id"] = pd.to_numeric(df["mal_tip_id"], errors="coerce").astype("Int64")
    df["hal_turu"] = pd.to_numeric(df["hal_turu"], errors="coerce").astype("Int64")
    for col in ("asgari_ucret", "azami_ucret", "ortalama_ucret"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in ("query_date", "bulten_date", "mal_adi", "mal_tip_adi", "birim"):
        df[col] = df[col].astype("string")

    df = df.sort_values(["query_date", "mal_id", "birim"]).reset_index(drop=True)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False, compression="snappy")

    latest_date = str(df["bulten_date"].max())
    latest_count = int(df.loc[df["bulten_date"] == latest_date, "mal_id"].nunique())

    return {
        "total_calendar_days": days_200 + days_204,
        "open_days_http_200": days_200,
        "closed_days_http_204": days_204,
        "raw_rows": int(len(df)),
        "unique_mal_id_all_time": int(df["mal_id"].nunique()),
        "min_bulten_date": str(df["bulten_date"].min()),
        "max_bulten_date": latest_date,
        "latest_day_product_count": latest_count,
        "parquet_path": str(output_parquet),
    }


def fetch_izmir_hal_range(
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    hal_dir: Path = RAW_HAL_DIR,
    output_parquet: Path = RAW_HAL_PARQUET,
    concurrency: int = 8,
    verify_endpoint: bool = True,
) -> dict[str, Any]:
    """Resumable, idempotent fetch of İzmir Hal prices from start_date to end_date."""
    ensure_directories()
    hal_dir.mkdir(parents=True, exist_ok=True)

    probe_info = None
    if verify_endpoint:
        probe_info = verify_izmir_hal_endpoint()
        logger.info(
            "Verified endpoint %s -> HTTP %d, %d items",
            probe_info["url"],
            probe_info["http_status"],
            probe_info["item_count"],
        )

    all_dates = _date_range(start_date, end_date)
    existing_by_year = _load_completed_dates(hal_dir)
    missing_by_year: dict[int, list[str]] = defaultdict(list)
    skipped_count = 0

    for d in all_dates:
        yr = int(d[:4])
        if d in existing_by_year[yr]:
            skipped_count += 1
        else:
            missing_by_year[yr].append(d)

    total_missing = sum(len(v) for v in missing_by_year.values())
    logger.info(
        "İzmir Hal fetch plan (%s..%s): %d already cached, %d missing",
        start_date,
        end_date,
        skipped_count,
        total_missing,
    )

    fetch_stats = {"fetched_200": 0, "fetched_204": 0}
    if total_missing > 0:
        fetch_stats = asyncio.run(
            _download_missing_dates(
                missing_by_year=missing_by_year,
                hal_dir=hal_dir,
                existing_by_year=existing_by_year,
                concurrency=min(8, max(1, concurrency)),
            )
        )

    if total_missing == 0 and output_parquet.exists():
        summary: dict[str, Any] = {
            "total_calendar_days": len(all_dates),
            "skipped_cached_days": skipped_count,
            "newly_fetched_200": 0,
            "newly_fetched_204": 0,
            "parquet_path": str(output_parquet),
            "rebuilt_parquet": False,
        }
    else:
        summary = consolidate_hal_parquet(hal_dir=hal_dir, output_parquet=output_parquet)
        summary["skipped_cached_days"] = skipped_count
        summary["newly_fetched_200"] = fetch_stats["fetched_200"]
        summary["newly_fetched_204"] = fetch_stats["fetched_204"]
        summary["rebuilt_parquet"] = True
    if probe_info:
        summary["endpoint_probe"] = probe_info
    return summary
