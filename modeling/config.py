"""Single source of truth for features, leakage, paths, and the temporal split."""

from __future__ import annotations

from pathlib import Path

SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "modeling"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

PREPROCESSED_CSV = PROJECT_ROOT / "preprocessed_data.csv"

TARGET = "DepDelay"

NUMERIC_FEATURES = [
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "Hour",
    "Origin_Departures_60Min",
    "DayOfWeek_sin",
    "DayOfWeek_cos",
    "Month_sin",
    "Month_cos",
    "Hour_sin",
    "Hour_cos",
]

LOW_CARD_CATEGORICAL = ["UniqueCarrier", "Origin", "Dest"]
HIGH_CARD_CATEGORICAL = ["Route"]
DROP_HIGH_CARD = ["TailNum", "FlightNum", "month_day"]

FEATURE_COLUMNS = NUMERIC_FEATURES + LOW_CARD_CATEGORICAL + HIGH_CARD_CATEGORICAL

# Columns that reveal the target. Must never appear in X.
LEAKAGE_COLUMNS = [
    "DepTime",
    "ArrTime",
    "ArrDelay",
    "ActualElapsedTime",
    "AirTime",
    "TaxiIn",
    "TaxiOut",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
    "Cancelled",
    "CancellationCode",
    "Diverted",
]

# Temporal split. Adjust after confirming the actual range in the data.
TRAIN_YEARS = list(range(1987, 2007))
VAL_YEAR = 2007
TEST_YEAR = 2008

# File names produced by prepare_modeling_data.py
TRAIN_FILE = "train.parquet"
VAL_FILE = "val.parquet"
TEST_FILE = "test.parquet"
TRAIN_SAMPLE_FILE = "train_sample.parquet"

# Bucket edges (in minutes) for bucket_mae calibration reporting.
DELAY_BUCKETS = [(-float("inf"), 0), (0, 15), (15, 60), (60, float("inf"))]
