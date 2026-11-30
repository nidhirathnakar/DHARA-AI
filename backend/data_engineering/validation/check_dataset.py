
import pandas as pd
from pathlib import Path

# Project root directory
ROOT = Path(__file__).resolve().parents[3]

# Dataset path
FILE_PATH = ROOT / "data" / "raw" / "chirps_global_500_locations.csv"

EXPECTED_LOCATIONS = 500
EXPECTED_MONTHS = 192

print("=" * 60)
print("          DHARA AI - DATASET VALIDATION")
print("=" * 60)

# 1. Check whether the dataset exists
if not FILE_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {FILE_PATH}"
    )

# 2. Load dataset
df = pd.read_csv(FILE_PATH)

print("\n1. DATASET OVERVIEW")
print("-" * 40)

print("Dataset shape:", df.shape)
print("Total records:", len(df))
print("Columns:", list(df.columns))

# 3. Check required columns
required_columns = [
    "point_id",
    "latitude",
    "longitude",
    "month",
    "rainfall_mm"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# 4. Convert columns to correct data types
df["month"] = pd.to_datetime(
    df["month"], format="%Y-%m", errors="coerce"
)

for col in ["latitude", "longitude", "rainfall_mm"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("\n2. LOCATION AND TIME COVERAGE")
print("-" * 40)

unique_locations = df["point_id"].nunique()
unique_months = df["month"].nunique()

print("Unique locations:", unique_locations)
print("Unique months:", unique_months)
print("Date range:", df["month"].min(), "to", df["month"].max())

print(
    "Expected records:",
    EXPECTED_LOCATIONS * EXPECTED_MONTHS
)

print("Actual records:", len(df))

# 5. Missing value analysis
print("\n3. MISSING VALUES")
print("-" * 40)

print(df.isnull().sum())

# 6. Duplicate analysis
print("\n4. DUPLICATE RECORDS")
print("-" * 40)

duplicates = df.duplicated(
    subset=["point_id", "month"]
).sum()

print("Duplicate location-month records:", duplicates)

# 7. Rainfall statistics
print("\n5. RAINFALL STATISTICS")
print("-" * 40)

print(df["rainfall_mm"].describe())

# 8. Invalid rainfall values
negative_values = (
    df["rainfall_mm"] < 0
).sum()

print("\nNegative rainfall records:", negative_values)

# 9. Coordinate validation
invalid_latitudes = (
    ~df["latitude"].between(-90, 90)
).sum()

invalid_longitudes = (
    ~df["longitude"].between(-180, 180)
).sum()

print("\n6. COORDINATE VALIDATION")
print("-" * 40)

print("Invalid latitudes:", invalid_latitudes)
print("Invalid longitudes:", invalid_longitudes)

# 10. Check missing location-month combinations
expected_pairs = unique_locations * EXPECTED_MONTHS
actual_unique_pairs = df.dropna(
    subset=["point_id", "month"]
).drop_duplicates(
    subset=["point_id", "month"]
).shape[0]

print("\n7. DATA COMPLETENESS")
print("-" * 40)

print("Expected location-month pairs:", expected_pairs)
print("Available unique pairs:", actual_unique_pairs)
print("Missing location-month pairs:", expected_pairs - actual_unique_pairs)

# 11. Final validation summary
print("\n8. VALIDATION SUMMARY")
print("-" * 40)

checks = {
    "Required columns present": len(missing_columns) == 0,
    "Expected location count": unique_locations == EXPECTED_LOCATIONS,
    "Expected month count": unique_months == EXPECTED_MONTHS,
    "No duplicate location-month records": duplicates == 0,
    "No negative rainfall values": negative_values == 0,
    "Valid latitude values": invalid_latitudes == 0,
    "Valid longitude values": invalid_longitudes == 0,
}

for check, passed in checks.items():
    print(f"{'PASS' if passed else 'CHECK'} - {check}")

print("\nValidation completed!")
print("=" * 60)
