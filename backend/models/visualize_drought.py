
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "processed" / "drought_screening"
    / "drought_screening_results.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "drought_screening"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 55)
    print("DHARA AI - DROUGHT VISUALISATION")
    print("=" * 55)

    df = pd.read_csv(INPUT_FILE)

    df["month"] = pd.to_datetime(df["month"])

    # ------------------------------------------
    # 1. DROUGHT CATEGORY DISTRIBUTION
    # ------------------------------------------

    print("\nGenerating category distribution chart...")

    category_counts = (
        df["drought_category"]
        .value_counts()
        .reindex([
            "Near Normal / Wetter",
            "Moderately Dry",
            "Severely Dry",
            "Extremely Dry",
            "Insufficient Data"
        ], fill_value=0)
    )

    plt.figure(figsize=(10, 6))

    category_counts.plot(
        kind="bar",
        edgecolor="black"
    )

    plt.title("DHARA AI - Drought Screening Distribution")
    plt.xlabel("Rainfall Condition")
    plt.ylabel("Number of Observations")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "drought_category_distribution.png",
        dpi=300
    )

    plt.close()

    # ------------------------------------------
    # 2. STANDARDISED ANOMALY DISTRIBUTION
    # ------------------------------------------

    print("Generating anomaly distribution chart...")

    valid_anomalies = df["standardised_anomaly"].dropna()

    plt.figure(figsize=(10, 6))

    plt.hist(
        valid_anomalies,
        bins=50,
        edgecolor="black"
    )

    plt.axvline(
        -2,
        linestyle="--",
        label="Extremely Dry threshold"
    )

    plt.axvline(
        -1.5,
        linestyle="--",
        label="Severely Dry threshold"
    )

    plt.axvline(
        -1,
        linestyle="--",
        label="Moderately Dry threshold"
    )

    plt.axvline(
        0,
        linestyle="-",
        label="Historical Average"
    )

    plt.title("Distribution of Standardised Rainfall Anomalies")
    plt.xlabel("Standardised Rainfall Anomaly")
    plt.ylabel("Frequency")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "rainfall_anomaly_distribution.png",
        dpi=300
    )

    plt.close()

    # ------------------------------------------
    # 3. LATEST AVAILABLE GEOGRAPHICAL SNAPSHOT
    # ------------------------------------------

    print("Generating geographical drought map...")

    latest_date = df.loc[
        df["standardised_anomaly"].notna(),
        "month"
    ].max()

    latest = df[
        (df["month"] == latest_date)
        & (df["standardised_anomaly"].notna())
    ].copy()

    colors = {
        "Near Normal / Wetter": "green",
        "Moderately Dry": "gold",
        "Severely Dry": "orange",
        "Extremely Dry": "red"
    }

    plt.figure(figsize=(12, 7))

    for category, color in colors.items():

        subset = latest[
            latest["drought_category"] == category
        ]

        plt.scatter(
            subset["longitude"],
            subset["latitude"],
            c=color,
            label=category,
            s=35,
            alpha=0.75,
            edgecolors="black",
            linewidths=0.3
        )

    plt.title(
        f"DHARA AI - Drought Screening Map ({latest_date:%B %Y})"
    )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")

    plt.xlim(-180, 180)
    plt.ylim(-60, 60)

    plt.grid(alpha=0.25)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "drought_screening_map.png",
        dpi=300
    )

    plt.close()

    # ------------------------------------------
    # SUMMARY
    # ------------------------------------------

    print("\nAll visualisations generated successfully!")

    print("\nLatest available month:", latest_date.strftime("%Y-%m"))

    print("Locations represented:", latest["point_id"].nunique())

    print("\nFiles saved:")

    print("1. drought_category_distribution.png")
    print("2. rainfall_anomaly_distribution.png")
    print("3. drought_screening_map.png")


if __name__ == "__main__":
    main()
