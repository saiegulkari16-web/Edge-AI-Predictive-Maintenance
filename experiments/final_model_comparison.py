import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "processed" / "train_FD001_features.csv"
TEST_PATH = BASE_DIR / "data" / "raw" / "cmapss" / "test_FD001.txt"
RUL_PATH = BASE_DIR / "data" / "raw" / "cmapss" / "RUL_FD001.txt"

OUTPUT_PATH = BASE_DIR / "data" / "processed" / "final_model_comparison.csv"


# ============================================================
# C-MAPSS COLUMN NAMES
# ============================================================

columns = (
    ["unit_id", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)


# Same sensors used by the existing project
SENSORS = [
    2, 3, 4, 6, 7,
    8, 9, 11, 12, 13,
    14, 15, 17, 20, 21
]


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("\n========== LOADING TRAINING DATA ==========")

train = pd.read_csv(TRAIN_PATH)

print("Training rows:", len(train))
print("Training engines:", train["unit_id"].nunique())


# ============================================================
# USE SAME 48 FEATURES
# ============================================================

feature_columns = [
    "setting_1",
    "setting_2",
    "setting_3"
]

for sensor in SENSORS:
    feature_columns.append(f"sensor_{sensor}")

for sensor in SENSORS:
    feature_columns.append(f"sensor_{sensor}_rolling_mean")
    feature_columns.append(f"sensor_{sensor}_rolling_std")


print("Number of features:", len(feature_columns))


# ============================================================
# TRAIN / TEST ENGINE SPLIT
# ============================================================

TRAIN_ENGINES = list(range(1, 81))
UNSEEN_ENGINES = list(range(81, 101))

train_data = train[train["unit_id"].isin(TRAIN_ENGINES)].copy()
unseen_data = train[train["unit_id"].isin(UNSEEN_ENGINES)].copy()

X_train = train_data[feature_columns]
y_train = train_data["RUL"]

X_unseen = unseen_data[feature_columns]
y_unseen = unseen_data["RUL"]


# ============================================================
# HELPER
# ============================================================

def evaluate_model(name, model, X_train, y_train, X_test, y_test):

    print(f"\n========== {name} ==========")

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    start = time.perf_counter()

    predictions = model.predict(X_test)

    inference_time = time.perf_counter() - start

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("Training time:", round(training_time, 4), "seconds")
    print("Inference time:", round(inference_time, 4), "seconds")
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))

    return {
        "Model": name,
        "Evaluation": "Unseen engines 81-100",
        "Features": len(feature_columns),
        "Training_Time_sec": training_time,
        "Inference_Time_sec": inference_time,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# ============================================================
# MODELS
# ============================================================

models = [
    (
        "Random Forest",
        RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
    ),
    (
        "Gradient Boosting",
        GradientBoostingRegressor(
            random_state=42
        )
    )
]


# ============================================================
# UNSEEN ENGINE EVALUATION
# ============================================================

results = []

for name, model in models:

    result = evaluate_model(
        name,
        model,
        X_train,
        y_train,
        X_unseen,
        y_unseen
    )

    results.append(result)


# ============================================================
# OFFICIAL NASA TEST DATA
# ============================================================

print("\n========== OFFICIAL NASA TEST DATA ==========")

test = pd.read_csv(
    TEST_PATH,
    sep=r"\s+",
    header=None,
    names=columns
)

# Create the SAME rolling features
test = test.sort_values(["unit_id", "cycle"]).copy()

for sensor in SENSORS:

    test[f"sensor_{sensor}_rolling_mean"] = (
        test.groupby("unit_id")[f"sensor_{sensor}"]
        .transform(
            lambda x: x.rolling(
                window=5,
                min_periods=1
            ).mean()
        )
    )

    test[f"sensor_{sensor}_rolling_std"] = (
        test.groupby("unit_id")[f"sensor_{sensor}"]
        .transform(
            lambda x: x.rolling(
                window=5,
                min_periods=1
            ).std()
        )
    )

    test[f"sensor_{sensor}_rolling_std"] = (
        test[f"sensor_{sensor}_rolling_std"]
        .fillna(0)
    )


# Final observed row from each official test engine
test_last = (
    test.sort_values(["unit_id", "cycle"])
    .groupby("unit_id")
    .tail(1)
    .sort_values("unit_id")
)


X_official = test_last[feature_columns]

actual_rul = pd.read_csv(
    RUL_PATH,
    header=None
).iloc[:, 0].values


# ============================================================
# OFFICIAL TEST MODEL EVALUATION
# ============================================================

for name, model in models:

    print(f"\n========== OFFICIAL TEST: {name} ==========")

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    start = time.perf_counter()

    predictions = model.predict(X_official)

    inference_time = time.perf_counter() - start

    mae = mean_absolute_error(actual_rul, predictions)
    rmse = np.sqrt(mean_squared_error(actual_rul, predictions))
    r2 = r2_score(actual_rul, predictions)

    print("Training time:", round(training_time, 4), "seconds")
    print("Inference time:", round(inference_time, 4), "seconds")
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))

    results.append({
        "Model": name,
        "Evaluation": "Official NASA FD001 test",
        "Features": len(feature_columns),
        "Training_Time_sec": training_time,
        "Inference_Time_sec": inference_time,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })


# ============================================================
# SAVE FINAL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n==============================================")
print("FINAL MODEL COMPARISON")
print("==============================================")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nSaved to:")
print(OUTPUT_PATH)