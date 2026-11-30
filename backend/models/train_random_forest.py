
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "splits"
OUTPUT_DIR = ROOT / "data" / "processed" / "random_forest"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "train_data.csv"
VALIDATION_FILE = DATA_DIR / "validation_data.csv"

MODEL_FILE = OUTPUT_DIR / "random_forest_model.joblib"
METRICS_FILE = OUTPUT_DIR / "random_forest_metrics.json"
PREDICTIONS_FILE = OUTPUT_DIR / "validation_predictions.csv"
IMPORTANCE_FILE = OUTPUT_DIR / "feature_importance.csv"


# --------------------------------------------------
# 2. FEATURES AND TARGET
# --------------------------------------------------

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


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

print("=" * 60)
print("DHARA AI - RANDOM FOREST MODEL TRAINING")
print("=" * 60)

train_df = pd.read_csv(TRAIN_FILE)
validation_df = pd.read_csv(VALIDATION_FILE)

print("\nTraining dataset shape:", train_df.shape)
print("Validation dataset shape:", validation_df.shape)

required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

for column in required_columns:
    if column not in train_df.columns:
        raise ValueError(f"Missing column in training data: {column}")

    if column not in validation_df.columns:
        raise ValueError(f"Missing column in validation data: {column}")


# --------------------------------------------------
# 4. PREPARE FEATURES AND TARGETS
# --------------------------------------------------

train_df = train_df.dropna(subset=[TARGET_COLUMN]).copy()
validation_df = validation_df.dropna(subset=[TARGET_COLUMN]).copy()

X_train = train_df[FEATURE_COLUMNS]
y_train = train_df[TARGET_COLUMN]

X_validation = validation_df[FEATURE_COLUMNS]
y_validation = validation_df[TARGET_COLUMN]

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_validation))

print("\nTraining target period:")
print(train_df["target_month"].min(), "to", train_df["target_month"].max())

print("\nValidation target period:")
print(
    validation_df["target_month"].min(),
    "to",
    validation_df["target_month"].max()
)


# --------------------------------------------------
# 5. BUILD RANDOM FOREST PIPELINE
# --------------------------------------------------

model = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "random_forest",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=18,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


# --------------------------------------------------
# 6. TRAIN MODEL
# --------------------------------------------------

print("\nTraining Random Forest...")
print("This may take a few minutes.")

model.fit(X_train, y_train)

print("Training completed successfully!")


# --------------------------------------------------
# 7. VALIDATION PREDICTIONS
# --------------------------------------------------

print("\nGenerating validation predictions...")

predictions = model.predict(X_validation)

# Rainfall cannot be negative.
predictions = np.maximum(predictions, 0)

# --------------------------------------------------
# 8. EVALUATION METRICS
# --------------------------------------------------

def calculate_metrics(actual, predicted):
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted))
    }


rf_metrics = calculate_metrics(y_validation, predictions)

print("\n" + "=" * 60)
print("RANDOM FOREST VALIDATION RESULTS")
print("=" * 60)

for metric, value in rf_metrics.items():
    print(f"{metric}: {value:.4f}")


# --------------------------------------------------
# 9. COMPARE WITH BASELINES
# --------------------------------------------------

baseline_df = validation_df.dropna(
    subset=["rainfall_lag_1", "rainfall_lag_11"]
).copy()

baseline_actual = baseline_df[TARGET_COLUMN]

persistence_predictions = baseline_df["rainfall_lag_1"]
seasonal_predictions = baseline_df["rainfall_lag_11"]

persistence_metrics = calculate_metrics(
    baseline_actual,
    persistence_predictions
)

seasonal_metrics = calculate_metrics(
    baseline_actual,
    seasonal_predictions
)

# Random Forest metrics on the same rows as both baselines
rf_comparison_predictions = model.predict(
    baseline_df[FEATURE_COLUMNS]
)

rf_comparison_predictions = np.maximum(
    rf_comparison_predictions, 0
)

rf_comparison_metrics = calculate_metrics(
    baseline_actual,
    rf_comparison_predictions
)

comparison = {
    "Persistence": persistence_metrics,
    "Seasonal Naive": seasonal_metrics,
    "Random Forest": rf_comparison_metrics
}

print("\n" + "=" * 60)
print("MODEL COMPARISON (SAME VALIDATION ROWS)")
print("=" * 60)

for model_name, metrics in comparison.items():
    print(f"\n{model_name}")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

best_model = min(
    comparison,
    key=lambda name: comparison[name]["MAE"]
)

print("\nBest model by validation MAE:", best_model)


# --------------------------------------------------
# 10. SAVE VALIDATION PREDICTIONS
# --------------------------------------------------

prediction_output = validation_df[
    [
        "month",
        "target_month",
        "point_id",
        "latitude",
        "longitude",
        TARGET_COLUMN
    ]
].copy()

prediction_output["random_forest_prediction"] = predictions

prediction_output.to_csv(
    PREDICTIONS_FILE,
    index=False
)


# --------------------------------------------------
# 11. SAVE FEATURE IMPORTANCE
# --------------------------------------------------

forest = model.named_steps["random_forest"]

importance_df = pd.DataFrame({
    "feature": FEATURE_COLUMNS,
    "importance": forest.feature_importances_
}).sort_values(
    by="importance",
    ascending=False
)

importance_df.to_csv(
    IMPORTANCE_FILE,
    index=False
)


# --------------------------------------------------
# 12. SAVE MODEL AND METRICS
# --------------------------------------------------

joblib.dump(model, MODEL_FILE)

results = {
    "model": "RandomForestRegressor",
    "training_rows": int(len(X_train)),
    "validation_rows": int(len(X_validation)),
    "features": FEATURE_COLUMNS,
    "random_forest_validation_metrics": rf_metrics,
    "comparison_on_common_validation_rows": comparison,
    "best_model_by_validation_MAE": best_model,
    "test_data_used": False
}

with open(METRICS_FILE, "w") as file:
    json.dump(results, file, indent=4)


# --------------------------------------------------
# 13. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 60)
print("RANDOM FOREST TRAINING COMPLETED")
print("=" * 60)

print("\nSaved files:")
print("Model:", MODEL_FILE)
print("Metrics:", METRICS_FILE)
print("Predictions:", PREDICTIONS_FILE)
print("Feature importance:", IMPORTANCE_FILE)

print("\nThe 2025 test dataset has NOT been used.")
print("=" * 60)
