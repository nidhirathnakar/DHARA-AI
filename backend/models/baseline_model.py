
import pandas as pd
import numpy as np
import json

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "data" / "processed" / "splits"

OUTPUT_DIR = ROOT / "data" / "processed" / "baseline"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD VALIDATION DATA
# ==========================================

print("=" * 60)
print("DHARA AI - BASELINE MODEL EVALUATION")
print("=" * 60)

validation = pd.read_csv(
    SPLIT_DIR / "validation_data.csv"
)

print("Validation dataset shape:", validation.shape)


# ==========================================
# 3. SELECT COMMON VALIDATION ROWS
# ==========================================

# Both baselines must be evaluated on exactly
# the same observations for a fair comparison.

required_columns = [
    "rainfall_lag_1",
    "rainfall_lag_11",
    "target_rainfall_mm"
]

evaluation_data = validation.dropna(
    subset=required_columns
).copy()

if evaluation_data.empty:
    raise ValueError(
        "No validation rows available for baseline evaluation."
    )

y_actual = evaluation_data["target_rainfall_mm"]

print(
    "Rows used for evaluation:",
    len(evaluation_data)
)

print(
    "Locations evaluated:",
    evaluation_data["point_id"].nunique()
)


# ==========================================
# 4. GENERATE BASELINE PREDICTIONS
# ==========================================

# Baseline 1: Previous month's rainfall
evaluation_data["persistence_prediction"] = (
    evaluation_data["rainfall_lag_1"]
)

# Baseline 2: Same month from previous year
evaluation_data["seasonal_prediction"] = (
    evaluation_data["rainfall_lag_11"]
)


# ==========================================
# 5. EVALUATION FUNCTION
# ==========================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(
        actual,
        predicted
    )

    return {
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
        "R2": round(float(r2), 4)
    }


# ==========================================
# 6. EVALUATE BOTH BASELINES
# ==========================================

persistence_metrics = calculate_metrics(
    y_actual,
    evaluation_data["persistence_prediction"]
)

seasonal_metrics = calculate_metrics(
    y_actual,
    evaluation_data["seasonal_prediction"]
)

results = {
    "evaluation_period": "2023-2024",
    "evaluation_rows": int(len(evaluation_data)),
    "persistence_baseline": persistence_metrics,
    "seasonal_naive_baseline": seasonal_metrics
}


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\nBASELINE MODEL RESULTS")
print("-" * 50)

print("\nPersistence Baseline:")
for metric, value in persistence_metrics.items():
    print(f"{metric}: {value}")

print("\nSeasonal Naive Baseline:")
for metric, value in seasonal_metrics.items():
    print(f"{metric}: {value}")


# ==========================================
# 8. SAVE METRICS
# ==========================================

with open(
    OUTPUT_DIR / "baseline_metrics.json",
    "w"
) as file:

    json.dump(
        results,
        file,
        indent=4
    )


# ==========================================
# 9. SAVE PREDICTIONS
# ==========================================

prediction_columns = [
    "point_id",
    "month",
    "target_month",
    "target_rainfall_mm",
    "persistence_prediction",
    "seasonal_prediction"
]

evaluation_data[prediction_columns].to_csv(
    OUTPUT_DIR / "baseline_predictions.csv",
    index=False
)


# ==========================================
# 10. IDENTIFY BETTER BASELINE
# ==========================================

if (
    persistence_metrics["MAE"]
    < seasonal_metrics["MAE"]
):
    print("\nBetter baseline: Persistence")
else:
    print("\nBetter baseline: Seasonal Naive")

print("\nBaseline evaluation completed!")
print("Results saved to:", OUTPUT_DIR)

print("=" * 60)
