"""CLI to verify and download real İzmir Hal (2016-2026) and macro datasets."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ml.config import END_DATE, START_DATE
from ml.ingestion.izmir_hal import fetch_izmir_hal_range
from ml.ingestion.macro import fetch_all_macro


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch HalVizyon real datasets.")
    parser.add_argument("--start-date", default=START_DATE)
    parser.add_argument("--end-date", default=END_DATE)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--skip-hal", action="store_true")
    parser.add_argument("--skip-macro", action="store_true")
    parser.add_argument("--diesel-csv", type=Path, default=None)
    parser.add_argument("--tufe-csv", type=Path, default=None)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    summary: dict[str, object] = {}
    exit_code = 0

    if not args.skip_macro:
        macro_report = fetch_all_macro(diesel_csv=args.diesel_csv, tufe_csv=args.tufe_csv)
        summary["macro"] = macro_report
        for k, v in macro_report["status"].items():
            if not v.get("ok"):
                exit_code = 1

    if not args.skip_hal:
        hal_report = fetch_izmir_hal_range(
            start_date=args.start_date,
            end_date=args.end_date,
            concurrency=args.concurrency,
            verify_endpoint=True,
        )
        summary["izmir_hal"] = hal_report

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
