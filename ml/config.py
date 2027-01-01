from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_HAL_DIR = RAW_DIR / "hal"
RAW_HAL_PARQUET = RAW_DIR / "izmir_hal_raw.parquet"

MACRO_DIR = DATA_DIR / "macro"
MACRO_TEMPLATES_DIR = MACRO_DIR / "templates"
USDTRY_DAILY_CSV = MACRO_DIR / "usdtry_daily.csv"
USDTRY_WEEKLY_CSV = MACRO_DIR / "usdtry_weekly.csv"
DIESEL_DAILY_CSV = MACRO_DIR / "diesel_izmir_daily.csv"
DIESEL_WEEKLY_CSV = MACRO_DIR / "diesel_weekly.csv"
TUFE_MONTHLY_CSV = MACRO_DIR / "tufe_monthly.csv"

PROCESSED_DIR = DATA_DIR / "processed"
CLEANED_HAL_PARQUET = PROCESSED_DIR / "hal_cleaned.parquet"
CLEANING_AUDIT_JSON = PROCESSED_DIR / "cleaning_audit.json"
SERVING_WINDOW_PARQUET = DATA_DIR / "serving_window.parquet"

MODELS_DIR = ROOT_DIR / "models"
MODEL_BUNDLE_PATH = MODELS_DIR / "model_bundle.joblib"
METRICS_JSON_PATH = MODELS_DIR / "metrics.json"

DOCS_DIR = ROOT_DIR / "docs"
MODEL_REPORT_PATH = DOCS_DIR / "model_report.md"

# Date boundaries
START_DATE = "2016-01-01"
END_DATE = "2026-12-31"
MACRO_HISTORY_START_DATE = "2015-01-01"
TUFE_HISTORY_START_MONTH = "2014-01"

# Multi-horizon forecasting task
HORIZONS = (7, 14)
DEFAULT_HORIZON = 7
HORIZON_DAYS = DEFAULT_HORIZON
CV_GAP_DAYS = DEFAULT_HORIZON
HOLDOUT_DAYS = 120
CV_FOLDS = 5
CV_VAL_DAYS = 120
SERVING_WINDOW_DAYS = 90

# Signal badge thresholds (% expected return) per horizon
SIGNAL_THRESHOLDS = {
    7: 2.0,
    14: 3.0,
}

# 10 flagship showcase products across SEBZE / MEYVE / İTHAL
SHOWCASE_SERIES_IDS = (
    "1596_KG",  # DOMATES SERA (SEBZE)
    "159_KG",   # SALATALIK (SEBZE)
    "106_KG",   # BİBER SİVRİ (SEBZE)
    "123_KG",   # PATATES DİĞER (SEBZE)
    "126_KG",   # SOĞAN KURU (SEBZE)
    "121_KG",   # PATLICAN UZUN (SEBZE)
    "1532_KG",  # LİMON LAMAS (MEYVE)
    "7_KG",     # ELMA STARKING (MEYVE)
    "29_KG",    # PORTAKAL (MEYVE)
    "54_KG",    # MUZ ITHAL (İTHAL)
)

# Official verified endpoints
IZMIR_HAL_API_BASE = "https://openapi.izmir.bel.tr/api/ibb/halfiyatlari/sebzemeyve"
YAHOO_USDTRY_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/TRY=X"
    "?period1=1420070400&period2=1798761600&interval=1d"
)
OPET_ARCHIVE_URL = "https://api.opet.com.tr/api/fuelprices/prices/archive"
OPET_IZMIR_PROVINCE_CODE = 35
OPET_BUCA_DISTRICT_CODE = "035026"
OPET_BORNOVA_DISTRICT_CODE = "035021"
EUROSTAT_HICP_I15_URL = (
    "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
    "prc_hicp_midx?geo=TR&coicop=CP00&unit=I15"
)
EUROSTAT_TEICP000_URL = (
    "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
    "teicp000?geo=TR"
)

CATEGORIES = ("SEBZE", "MEYVE", "İTHAL")


def ensure_directories() -> None:
    for d in (RAW_HAL_DIR, MACRO_DIR, MACRO_TEMPLATES_DIR, PROCESSED_DIR, MODELS_DIR, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)
