
import pandas as pd
import numpy as np
from pathlib import Path

# Project root directory
ROOT = Path(__file__).resolve().parents[3]

# Input and output paths
INPUT_FILE = (
    ROOT / "data" / "raw" /
    "chirps_global_500_locations.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" /
    "climate_data_cleaned.csv"
)

# Load dataset
print("Loading CHIRPS dataset...")

df = pd.read_csv(INPUT_FILE)

print("Original shape:", df.shape)

# -----------------------------------
# 1. DATA TYPE CONVERSION
# -----------------------------------

df["month"] = pd.to_datetime(
    df["month"],
    format="%Y-%m",
    errors="coerce"
)

df["rainfall_mm"] = pd.to_numeric(
    df["rainfall_mm"],
    errors="coerce"
)

df["latitude"] = pd.to_numeric(
    df["latitude"],
    errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"],
    errors="coerce"
)

# -----------------------------------
# 2. REMOVE DUPLICATES
# -----------------------------------

df = df.drop_duplicates(
    subset=["point_id", "month"]
)

# -----------------------------------
# 3. VALIDATE VALUES
# -----------------------------------

df.loc[
    df["rainfall_mm"] < 0,
    "rainfall_mm"
] = np.nan

df = df.dropna(
    subset=[
        "point_id",
        "latitude",
        "longitude",
        "month"
    ]
)

# -----------------------------------
# 4. SORT DATA
# -----------------------------------

df = df.sort_values(
    ["point_id", "month"]
).reset_index(drop=True)

# -----------------------------------
# 5. DATA QUALITY REPORT
# -----------------------------------

print("\nMissing values:")
print(df.isnull().sum())

print("\nRainfall statistics:")
print(df["rainfall_mm"].describe())

print("\nUnique locations:", df["point_id"].nunique())

print("\nUnique months:", df["month"].nunique())

# -----------------------------------
# 6. SAVE CLEANED DATA
# -----------------------------------

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nCleaned dataset saved!")
print("Output:", OUTPUT_FILE)
print("Final shape:", df.shape)
