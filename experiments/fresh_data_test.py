from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd

from edge.input_validator import validate_csv


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "new_machine_test.csv"
MODEL_FILE = BASE_DIR / "ml" / "models" / "random_forest_rul.pkl"
FEATURE_FILE = BASE_DIR / "ml" / "models" / "feature_columns.pkl"


SENSORS = [
    2, 3, 4, 6, 7,
    8, 9, 11, 12, 13,
    14, 15, 17, 20, 21
]


print("\n========== FRESH DATA VALIDATION ==========")

validation = validate_csv(INPUT_FILE)

print("Validation result:", validation["valid"])
print(validation["message"])

if not validation["valid"]:
    print(validation)
    raise SystemExit("Fresh data rejected.")


print("\n========== FEATURE ENGINEERING ==========")

data = pd.read_csv(INPUT_FILE)

data = data.sort_values(
    ["unit_id", "cycle"]
).copy()

for sensor in SENSORS:

    sensor_column = f"sensor_{sensor}"

    data[f"{sensor_column}_rolling_mean"] = (
        data.groupby("unit_id")[sensor_column]
        .transform(
            lambda x: x.rolling(
                window=5,
                min_periods=1
            ).mean()
        )
    )

    data[f"{sensor_column}_rolling_std"] = (
        data.groupby("unit_id")[sensor_column]
        .transform(
            lambda x: x.rolling(
                window=5,
                min_periods=1
            ).std()
        )
        .fillna(0)
    )


print("Feature engineering completed.")


print("\n========== LOADING MODEL ==========")

model = joblib.load(MODEL_FILE)
feature_columns = joblib.load(FEATURE_FILE)

print("Model loaded.")
print("Required model features:", len(feature_columns))


missing_features = [
    feature
    for feature in feature_columns
    if feature not in data.columns
]

if missing_features:
    print("Missing model features:")
    for feature in missing_features:
        print(" -", feature)

    raise SystemExit("Fresh data cannot be processed.")


print("\n========== FRESH DATA PREDICTION ==========")

latest_row = (
    data.sort_values("cycle")
    .iloc[-1]
)

input_data = latest_row[feature_columns].to_frame().T

prediction = model.predict(input_data)[0]

print("Machine ID:", int(latest_row["unit_id"]))
print("Latest cycle:", int(latest_row["cycle"]))
print("Predicted RUL:", round(float(prediction), 2), "cycles")

print("\n==========================================")
print("FRESH DATA TEST COMPLETED")
print("==========================================")