
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "climate_data_cleaned.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "climate_features.csv"


# ==========================================
# 2. LOAD DATA
# ==========================================

print("=" * 60)
print("DHARA AI - FEATURE ENGINEERING")
print("=" * 60)

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input dataset not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

df["month"] = (
    pd.to_datetime(df["month"], errors="coerce")
    .dt.to_period("M")
    .dt.to_timestamp()
)

for col in ["latitude", "longitude", "rainfall_mm"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["point_id", "month"])

df = df.drop_duplicates(
    subset=["point_id", "month"]
)

df = df.sort_values(
    ["point_id", "month"]
)

print("Input shape:", df.shape)
print("Locations:", df["point_id"].nunique())


# ==========================================
# 3. CREATE MONTHLY TIMELINE
# ==========================================

all_months = pd.date_range(
    start="2010-01-01",
    end="2025-12-01",
    freq="MS"
)

print("Number of months:", len(all_months))


# ==========================================
# 4. FEATURE ENGINEERING
# ==========================================

feature_frames = []

for point_id, group in df.groupby("point_id"):

    group = group.sort_values("month").copy()

    latitude = group["latitude"].dropna()
    longitude = group["longitude"].dropna()

    if latitude.empty or longitude.empty:
        print(f"Skipping {point_id}: missing coordinates")
        continue

    # Reindex to continuous monthly timeline
    rainfall = (
        group.set_index("month")["rainfall_mm"]
        .reindex(all_months)
    )

    features = pd.DataFrame(index=all_months)

    features["point_id"] = point_id
    features["latitude"] = latitude.iloc[0]
    features["longitude"] = longitude.iloc[0]

    # --------------------------
    # Lag Features
    # --------------------------

    features["rainfall_lag_1"] = rainfall.shift(1)
    features["rainfall_lag_2"] = rainfall.shift(2)
    features["rainfall_lag_3"] = rainfall.shift(3)
    features["rainfall_lag_6"] = rainfall.shift(6)
    features["rainfall_lag_12"] = rainfall.shift(12)
    features["rainfall_lag_11"] = rainfall.shift(11)

    # --------------------------
    # Rolling Rainfall Averages
    # --------------------------

    previous_rainfall = rainfall.shift(1)

    features["rolling_mean_3"] = (
        previous_rainfall.rolling(3, min_periods=3).mean()
    )

    features["rolling_mean_6"] = (
        previous_rainfall.rolling(6, min_periods=6).mean()
    )

    features["rolling_mean_12"] = (
        previous_rainfall.rolling(12, min_periods=12).mean()
    )

    # --------------------------
    # Seasonal Features
    # --------------------------

    month_number = features.index.month

    features["month_sin"] = np.sin(
        2 * np.pi * month_number / 12
    )

    features["month_cos"] = np.cos(
        2 * np.pi * month_number / 12
    )

    # --------------------------
    # Next Month Target
    # --------------------------

    features["target_rainfall_mm"] = rainfall.shift(-1)

    features["target_month"] = (
        features.index + pd.offsets.MonthBegin(1)
    )

    features.index.name = "month"

    feature_frames.append(features.reset_index())


# ==========================================
# 5. COMBINE LOCATION DATA
# ==========================================

if not feature_frames:
    raise ValueError("No valid locations found.")

feature_df = pd.concat(
    feature_frames,
    ignore_index=True
)

feature_df = feature_df.sort_values(
    ["point_id", "month"]
).reset_index(drop=True)


# ==========================================
# 6. REMOVE ROWS WITHOUT TARGET
# ==========================================

feature_df = feature_df.dropna(
    subset=["target_rainfall_mm"]
).reset_index(drop=True)


# ==========================================
# 7. VALIDATE FEATURES
# ==========================================

feature_columns = [
    "rainfall_lag_1",
    "rainfall_lag_2",
    "rainfall_lag_3",
    "rainfall_lag_6",
    "rainfall_lag_11",
    "rainfall_lag_12",
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_mean_12",
    "month_sin",
    "month_cos",
    "latitude",
    "longitude"
]

print("\nFeature dataset shape:", feature_df.shape)

print("\nMissing values:")
print(feature_df.isnull().sum())

print("\nTarget statistics:")
print(feature_df["target_rainfall_mm"].describe())


# ==========================================
# 8. SAVE DATASET
# ==========================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

feature_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nFeature engineering completed!")
print("Saved to:", OUTPUT_FILE)

print("=" * 60)
