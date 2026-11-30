
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "splits"
MODEL_DIR = ROOT / "data" / "processed" / "random_forest"

TEST_FILE = DATA_DIR / "test_data.csv"
MODEL_FILE = MODEL_DIR / "random_forest_model.joblib"

OUTPUT_DIR = ROOT / "data" / "processed" / "final_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FEATURES AND TARGET
# ============================================================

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


# ============================================================
# 3. METRIC FUNCTION
# ============================================================

def calculate_metrics(actual, predicted):
    return {
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),
        "RMSE": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
        "R2": float(
            r2_score(actual, predicted)
        )
    }


# ============================================================
# 4. LOAD TEST DATA AND SAVED MODEL
# ============================================================

print("=" * 65)
print("DHARA AI - FINAL MODEL EVALUATION")
print("=" * 65)

if not TEST_FILE.exists():
    raise FileNotFoundError(f"Test dataset not found: {TEST_FILE}")

if not MODEL_FILE.exists():
    raise FileNotFoundError(f"Saved model not found: {MODEL_FILE}")

test_df = pd.read_csv(TEST_FILE)

print("\nTest dataset shape:", test_df.shape)

required_columns = FEATURE_COLUMNS + [
    TARGET_COLUMN,
    "target_month",
    "point_id",
    "latitude",
    "longitude"
]

missing_columns = [
    column for column in required_columns
    if column not in test_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

test_df["target_month"] = pd.to_datetime(
    test_df["target_month"]
)

# Keep rows with valid targets.
test_df = test_df.dropna(
    subset=[TARGET_COLUMN]
).copy()

if test_df.empty:
    raise ValueError("No valid test targets found.")

model = joblib.load(MODEL_FILE)

print("Saved Random Forest model loaded successfully.")

print("\nTest target period:")
print(
    test_df["target_month"].min(),
    "to",
    test_df["target_month"].max()
)

print("Valid test rows:", len(test_df))
print("Locations:", test_df["point_id"].nunique())


# ============================================================
# 5. PREPARE TEST FEATURES
# ============================================================

X_test = test_df[FEATURE_COLUMNS]
y_test = test_df[TARGET_COLUMN]

# The saved pipeline handles missing feature values.
print("\nGenerating predictions on unseen 2025 data...")

rf_predictions = model.predict(X_test)

# Rainfall cannot be negative.
rf_predictions = np.maximum(rf_predictions, 0)

print("Predictions generated successfully.")


# ============================================================
# 6. RANDOM FOREST TEST METRICS
# ============================================================

rf_metrics = calculate_metrics(
    y_test,
    rf_predictions
)

print("\n" + "=" * 65)
print("RANDOM FOREST - TEST RESULTS")
print("=" * 65)

for metric, value in rf_metrics.items():
    print(f"{metric}: {value:.4f}")


# ============================================================
# 7. BASELINE COMPARISON
# ============================================================

comparison_df = test_df.dropna(
    subset=[
        "rainfall_lag_1",
        "rainfall_lag_11"
    ]
).copy()

if comparison_df.empty:
    raise ValueError("No common rows available for baseline comparison.")

common_actual = comparison_df[TARGET_COLUMN]

persistence_predictions = comparison_df[
    "rainfall_lag_1"
].to_numpy()

seasonal_predictions = comparison_df[
    "rainfall_lag_11"
].to_numpy()

rf_common_predictions = model.predict(
    comparison_df[FEATURE_COLUMNS]
)

rf_common_predictions = np.maximum(
    rf_common_predictions, 0
)

comparison = {
    "Persistence": calculate_metrics(
        common_actual,
        persistence_predictions
    ),
    "Seasonal Naive": calculate_metrics(
        common_actual,
        seasonal_predictions
    ),
    "Random Forest": calculate_metrics(
        common_actual,
        rf_common_predictions
    )
}

print("\n" + "=" * 65)
print("TEST COMPARISON - SAME TEST ROWS")
print("=" * 65)

for model_name, metrics in comparison.items():
    print(f"\n{model_name}")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

best_model = min(
    comparison,
    key=lambda name: comparison[name]["MAE"]
)

print("\nBest model by test MAE:", best_model)


# ============================================================
# 8. SAVE TEST PREDICTIONS
# ============================================================

prediction_output = test_df[
    [
        "month",
        "target_month",
        "point_id",
        "latitude",
        "longitude",
        TARGET_COLUMN
    ]
].copy()

prediction_output["random_forest_prediction"] = rf_predictions

prediction_output["prediction_error"] = (
    prediction_output["random_forest_prediction"]
    - prediction_output[TARGET_COLUMN]
)

prediction_output["absolute_error"] = (
    prediction_output["prediction_error"].abs()
)

prediction_output.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)


# ============================================================
# 9. LOCATION-WISE ERROR ANALYSIS
# ============================================================

location_metrics = (
    prediction_output
    .groupby("point_id")
    .agg(
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
        actual_mean_rainfall=(TARGET_COLUMN, "mean"),
        predicted_mean_rainfall=(
            "random_forest_prediction", "mean"
        ),
        MAE=("absolute_error", "mean"),
        RMSE=(
            "prediction_error",
            lambda x: float(np.sqrt(np.mean(np.square(x))))
        ),
        months_evaluated=(TARGET_COLUMN, "count")
    )
    .reset_index()
    .sort_values("MAE", ascending=False)
)

location_metrics.to_csv(
    OUTPUT_DIR / "location_wise_metrics.csv",
    index=False
)

print("\nLocation-wise analysis saved.")
print("\nLocations with highest MAE:")
print(
    location_metrics[
        ["point_id", "MAE", "months_evaluated"]
    ].head(10).to_string(index=False)
)


# ============================================================
# 10. MONTHLY ACTUAL VS PREDICTED RAINFALL
# ============================================================

monthly_comparison = (
    prediction_output
    .groupby("target_month")
    .agg(
        actual_mean=(TARGET_COLUMN, "mean"),
        predicted_mean=(
            "random_forest_prediction", "mean"
        )
    )
    .reset_index()
)

monthly_comparison.to_csv(
    OUTPUT_DIR / "monthly_rainfall_comparison.csv",
    index=False
)

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_comparison["target_month"],
    monthly_comparison["actual_mean"],
    marker="o",
    label="Actual rainfall"
)

plt.plot(
    monthly_comparison["target_month"],
    monthly_comparison["predicted_mean"],
    marker="o",
    label="Predicted rainfall"
)

plt.title("DHARA AI - Actual vs Predicted Monthly Rainfall (2025)")
plt.xlabel("Target month")
plt.ylabel("Mean rainfall (mm)")
plt.legend()
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "monthly_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# ============================================================
# 11. ACTUAL VS PREDICTED SCATTER PLOT
# ============================================================

plt.figure(figsize=(8, 8))

plt.scatter(
    y_test,
    rf_predictions,
    alpha=0.25
)

max_value = max(
    float(y_test.max()),
    float(rf_predictions.max())
)

plt.plot(
    [0, max_value],
    [0, max_value],
    linestyle="--",
    label="Perfect prediction"
)

plt.title("DHARA AI - Actual vs Predicted Rainfall (2025)")
plt.xlabel("Actual rainfall (mm)")
plt.ylabel("Predicted rainfall (mm)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted_scatter.png",
    dpi=300
)

plt.close()


# ============================================================
# 12. SAVE FINAL METRICS
# ============================================================

results = {
    "evaluation": "Independent 2025 test evaluation",
    "model": "RandomForestRegressor",
    "test_rows": int(len(test_df)),
    "locations_evaluated": int(
        test_df["point_id"].nunique()
    ),
    "target_period": {
        "start": str(test_df["target_month"].min().date()),
        "end": str(test_df["target_month"].max().date())
    },
    "random_forest_test_metrics": rf_metrics,
    "comparison_on_common_test_rows": comparison,
    "best_model_by_test_MAE": best_model,
    "test_data_used_for_training": False
}

with open(
    OUTPUT_DIR / "final_test_metrics.json",
    "w"
) as file:
    json.dump(results, file, indent=4)


# ============================================================
# 13. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("FINAL MODEL EVALUATION COMPLETED")
print("=" * 65)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")
print("- final_test_metrics.json")
print("- test_predictions.csv")
print("- location_wise_metrics.csv")
print("- monthly_rainfall_comparison.csv")
print("- monthly_actual_vs_predicted.png")
print("- actual_vs_predicted_scatter.png")

print("\nThe saved model was not retrained.")
print("The 2025 dataset was used only for evaluation.")

print("=" * 65)
