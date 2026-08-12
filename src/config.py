from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data" / "input"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
POWERBI_DATA_DIR = PROJECT_ROOT / "powerbi" / "data"
SCREENSHOT_DIR = PROJECT_ROOT / "assets" / "screenshots"

INPUT_FILE = INPUT_DIR / "daily_demand.csv"
TARGET_COLUMN = "daily_demand_mgd"

FEATURE_COLUMNS = [
    "temperature_f",
    "rainfall_in",
    "is_weekend",
    "is_holiday",
    "day_of_week",
    "month",
    "trend_day",
    "sin_doy",
    "cos_doy",
    "lag_1",
    "lag_7",
    "rolling_7",
    "rolling_28",
]

TEST_DAYS = 90
FUTURE_DAYS = 30
RANDOM_STATE = 42
