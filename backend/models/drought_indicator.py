
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "climate_data_cleaned.csv"

OUTPUT_DIR = ROOT / "data" / "processed" / "drought_screening"
OUTPUT_FILE = OUTPUT_DIR / "drought_screening_results.csv"


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MIN_HISTORY_YEARS = 8

REQUIRED_COLUMNS = [
    "point_id",
    "latitude",
    "longitude",
    "month",
    "rainfall_mm",
]


# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_data():

    print("\nLoading climate dataset...")

    df = pd.read_csv(INPUT_FILE)

    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["month"] = pd.to_datetime(df["month"])

    df["month"] = df["month"].dt.to_period("M").dt.to_timestamp()

    df = df.sort_values(["point_id", "month"])

    if df.duplicated(["point_id", "month"]).any():
        raise ValueError(
            "Duplicate monthly records found for a location."
        )

    print("Dataset shape:", df.shape)
    print("Unique locations:", df["point_id"].nunique())

    return df


# --------------------------------------------------
# CALCULATE ROLLING 3-MONTH RAINFALL
# --------------------------------------------------

def calculate_rolling_rainfall(df):

    print("\nCalculating rolling 3-month rainfall...")

    results = []

    for point_id, group in df.groupby("point_id"):

        group = group.sort_values("month").copy()

        group = group.set_index("month")

        # Ensure every calendar month is represented.
        full_months = pd.date_range(
            start=group.index.min(),
            end=group.index.max(),
            freq="MS"
        )

        group = group.reindex(full_months)

        group.index.name = "month"

        group["point_id"] = point_id

        # Coordinates are constant for each location.
        for column in ["latitude", "longitude"]:
            group[column] = group[column].ffill().bfill()

        # Missing rainfall remains NaN.
        group["rolling_3m_rainfall_mm"] = (
            group["rainfall_mm"]
            .rolling(window=3, min_periods=3)
            .sum()
        )

        group = group.reset_index()

        results.append(group)

    result = pd.concat(results, ignore_index=True)

    print("Rolling rainfall calculation completed.")

    return result


# --------------------------------------------------
# CALCULATE STANDARDISED RAINFALL ANOMALY
# --------------------------------------------------

def calculate_anomalies(df):

    print("\nCalculating standardised rainfall anomalies...")

    df["calendar_month"] = df["month"].dt.month

    # Compare each location's rainfall with its own
    # historical values for the same calendar month.
    grouped = df.groupby(
        ["point_id", "calendar_month"]
    )["rolling_3m_rainfall_mm"]

    df["historical_mean_mm"] = grouped.transform("mean")

    df["historical_std_mm"] = grouped.transform("std")

    df["historical_sample_count"] = grouped.transform("count")

    # Require sufficient historical observations.
    valid_history = (
        df["historical_sample_count"] >= MIN_HISTORY_YEARS
    ) & (df["historical_std_mm"] > 0)

    df["standardised_anomaly"] = np.nan

    df.loc[valid_history, "standardised_anomaly"] = (
        (
            df.loc[valid_history, "rolling_3m_rainfall_mm"]
            - df.loc[valid_history, "historical_mean_mm"]
        )
        / df.loc[valid_history, "historical_std_mm"]
    )

    print("Anomaly calculation completed.")

    return df


# --------------------------------------------------
# CLASSIFY DROUGHT CONDITIONS
# --------------------------------------------------

def classify_conditions(df):

    print("\nClassifying rainfall conditions...")

    anomaly = df["standardised_anomaly"]

    conditions = [
        anomaly <= -2.0,
        (anomaly > -2.0) & (anomaly <= -1.5),
        (anomaly > -1.5) & (anomaly <= -1.0),
        anomaly > -1.0,
    ]

    categories = [
        "Extremely Dry",
        "Severely Dry",
        "Moderately Dry",
        "Near Normal / Wetter",
    ]

    df["drought_category"] = np.select(
        conditions,
        categories,
        default="Insufficient Data"
    )

    return df


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def save_results(df):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_columns = [
        "point_id",
        "latitude",
        "longitude",
        "month",
        "rainfall_mm",
        "rolling_3m_rainfall_mm",
        "historical_mean_mm",
        "historical_std_mm",
        "historical_sample_count",
        "standardised_anomaly",
        "drought_category",
    ]

    df[output_columns].to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nDrought screening results saved!")
    print("Output:", OUTPUT_FILE)

    print("\nCategory distribution:")

    print(
        df["drought_category"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nMissing anomaly values:")

    print(
        df["standardised_anomaly"].isna().sum()
    )

    print("\nFinal output shape:", df.shape)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("DHARA AI - DROUGHT SCREENING INDICATOR")
    print("=" * 55)

    df = load_data()

    df = calculate_rolling_rainfall(df)

    df = calculate_anomalies(df)

    df = classify_conditions(df)

    save_results(df)

    print("\nDrought screening pipeline completed successfully!")


if __name__ == "__main__":
    main()
