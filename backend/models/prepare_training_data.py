
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "processed" /
    "climate_features.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "splits"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD FEATURE DATASET
# ==========================================

print("=" * 60)
print("DHARA AI - ML DATASET PREPARATION")
print("=" * 60)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Feature dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

df["month"] = pd.to_datetime(df["month"])
df["target_month"] = pd.to_datetime(df["target_month"])

print("Original dataset shape:", df.shape)


# ==========================================
# 3. DEFINE MODEL FEATURES AND TARGET
# ==========================================

FEATURE_COLUMNS = [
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

TARGET_COLUMN = "target_rainfall_mm"

REQUIRED_COLUMNS = (
    FEATURE_COLUMNS +
    [TARGET_COLUMN, "target_month", "point_id", "month"]
)

missing_columns = [
    col for col in REQUIRED_COLUMNS
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

# Keep rows with valid targets.
# Missing input features are retained for later
# imputation inside the model pipeline.

df = df.dropna(
    subset=[TARGET_COLUMN, "target_month"]
).copy()

print("Rows with valid targets:", len(df))


# ==========================================
# 4. CHECK TARGET DATE ALIGNMENT
# ==========================================

expected_target_month = (
    df["month"] + pd.offsets.MonthBegin(1)
)

if not (
    df["target_month"].reset_index(drop=True)
    .equals(expected_target_month.reset_index(drop=True))
):
    raise ValueError(
        "Some target months are not one month after feature months."
    )

print("Target month alignment: PASS")


# ==========================================
# 5. CHRONOLOGICAL DATA SPLIT
# ==========================================

train_data = df[
    df["target_month"].dt.year.between(2010, 2022)
].copy()

validation_data = df[
    df["target_month"].dt.year.between(2023, 2024)
].copy()

test_data = df[
    df["target_month"].dt.year == 2025
].copy()


# ==========================================
# 6. VERIFY SPLITS
# ==========================================

if train_data.empty or validation_data.empty or test_data.empty:
    raise ValueError(
        "One or more splits are empty. Check target date coverage."
    )

print("\nDATA SPLIT SUMMARY")
print("-" * 40)

for name, dataset in [
    ("Training", train_data),
    ("Validation", validation_data),
    ("Testing", test_data)
]:
    print(f"\n{name} dataset:")
    print("Rows:", len(dataset))
    print("Locations:", dataset["point_id"].nunique())
    print(
        "Target period:",
        dataset["target_month"].min(),
        "to",
        dataset["target_month"].max()
    )


# ==========================================
# 7. SAVE DATASETS
# ==========================================

train_data.to_csv(
    OUTPUT_DIR / "train_data.csv",
    index=False
)

validation_data.to_csv(
    OUTPUT_DIR / "validation_data.csv",
    index=False
)

test_data.to_csv(
    OUTPUT_DIR / "test_data.csv",
    index=False
)


# ==========================================
# 8. FEATURE MISSING VALUE REPORT
# ==========================================

print("\nMISSING FEATURE VALUES")

for name, dataset in [
    ("Training", train_data),
    ("Validation", validation_data),
    ("Testing", test_data)
]:
    print(f"\n{name}:")
    print(dataset[FEATURE_COLUMNS].isnull().sum())


print("\nAll datasets saved successfully!")
print("Output directory:", OUTPUT_DIR)

print("=" * 60)
