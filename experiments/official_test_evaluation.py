import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TEST_PATH = "data/raw/cmapss/test_FD001.txt"
RUL_PATH = "data/raw/cmapss/RUL_FD001.txt"
MODEL_PATH = "ml/models/random_forest_rul.pkl"
FEATURE_PATH = "ml/models/feature_columns.pkl"
OUTPUT_PATH = "data/processed/official_test_predictions.csv"

COLUMN_NAMES = [
    "unit_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
    "sensor_1",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_5",
    "sensor_6",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_10",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_16",
    "sensor_17",
    "sensor_18",
    "sensor_19",
    "sensor_20",
    "sensor_21",
]

SENSOR_COLUMNS = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_6",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]

print("\n========== OFFICIAL NASA TEST EVALUATION ==========")

print("\nLoading official test data...")

test_data = pd.read_csv(
    TEST_PATH,
    sep=r"\s+",
    header=None,
    names=COLUMN_NAMES
)

print("Test shape:", test_data.shape)
print("Test engines:", test_data["unit_id"].nunique())

print("\nCreating rolling features...")

test_data = test_data.sort_values(
    ["unit_id", "cycle"]
).reset_index(drop=True)

for sensor in SENSOR_COLUMNS:

    test_data[f"{sensor}_rolling_mean"] = (
        test_data.groupby("unit_id")[sensor]
        .transform(
            lambda x: x.rolling(
                window=5,
                min_periods=1
            ).mean()
        )
    )

    test_data[f"{sensor}_rolling_std"] = (
        test_data.groupby("unit_id")[sensor]
        .transform(
            lambda x: x.rolling(
                window=5,
                min_periods=1
            ).std()
        )
    )

rolling_std_columns = [
    column
    for column in test_data.columns
    if column.endswith("_rolling_std")
]

test_data[rolling_std_columns] = (
    test_data[rolling_std_columns].fillna(0)
)

print("Feature engineering completed.")

print("\nLoading model and feature list...")

model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURE_PATH)

print("Expected features:", len(feature_columns))

print("\nSelecting final cycle of each test engine...")

final_rows = (
    test_data
    .sort_values(["unit_id", "cycle"])
    .groupby("unit_id")
    .tail(1)
    .sort_values("unit_id")
    .reset_index(drop=True)
)

print("Final engine rows:", final_rows.shape)

print("\nMaking predictions...")

predictions = model.predict(
    final_rows[feature_columns]
)

print("Predictions generated.")

print("\nLoading NASA ground-truth RUL...")

true_rul = pd.read_csv(
    RUL_PATH,
    header=None,
    names=["Actual_RUL"]
)

if len(true_rul) != len(final_rows):
    raise ValueError(
        "Number of NASA RUL values does not match "
        "number of test engines."
    )

results = pd.DataFrame({
    "unit_id": final_rows["unit_id"].astype(int),
    "last_cycle": final_rows["cycle"].astype(int),
    "Actual_RUL": true_rul["Actual_RUL"].astype(float),
    "Predicted_RUL": predictions
})

results["Absolute_Error"] = (
    results["Actual_RUL"] -
    results["Predicted_RUL"]
).abs()

mae = mean_absolute_error(
    results["Actual_RUL"],
    results["Predicted_RUL"]
)

rmse = mean_squared_error(
    results["Actual_RUL"],
    results["Predicted_RUL"]
) ** 0.5

r2 = r2_score(
    results["Actual_RUL"],
    results["Predicted_RUL"]
)

print("\n========== OFFICIAL NASA RESULTS ==========")

print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

print("\n========== SAMPLE RESULTS ==========")

print(
    results.head(10).to_string(index=False)
)

results.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nResults saved to:")
print(OUTPUT_PATH)

print("\n==============================================")
print("OFFICIAL NASA TEST EVALUATION COMPLETED")
print("==============================================")
