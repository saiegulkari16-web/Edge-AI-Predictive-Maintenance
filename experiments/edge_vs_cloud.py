import time
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/processed/train_FD001_features.csv"

MODEL_PATH = "ml/models/random_forest_rul.pkl"
FEATURE_PATH = "ml/models/feature_columns.pkl"

RESULT_PATH = "experiments/results/edge_vs_nonedge_results.csv"


# ============================================================
# EDGE FEATURE SELECTION
# ============================================================

# These are the sensors that were identified earlier as
# highly related to RUL.

IMPORTANT_SENSORS = [
    "sensor_11",
    "sensor_4",
    "sensor_12",
    "sensor_7",
    "sensor_15",
    "sensor_21",
    "sensor_20",
    "sensor_2",
    "sensor_17",
    "sensor_3"
]


# ============================================================
# LOAD DATA
# ============================================================

print("\n==========================================")
print("STEP 22 - EDGE VS NON-EDGE EXPERIMENT")
print("==========================================")

print("\n========== LOADING DATA ==========")

data = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.")
print("Dataset shape:", data.shape)


# ============================================================
# TRAIN / TEST ENGINE SPLIT
# ============================================================

print("\n========== SPLITTING DATA ==========")

all_units = sorted(data["unit_id"].unique())

train_units = all_units[:80]
test_units = all_units[80:]

train_data = data[data["unit_id"].isin(train_units)].copy()
test_data = data[data["unit_id"].isin(test_units)].copy()

print("Total engines:", len(all_units))
print("Training engines:", len(train_units))
print("Testing engines:", len(test_units))

print("Training data:", train_data.shape)
print("Testing data:", test_data.shape)


# ============================================================
# LOAD EXISTING FEATURE LIST
# ============================================================

feature_columns = joblib.load(FEATURE_PATH)

print("\nTotal engineered features:", len(feature_columns))


# ============================================================
# REMOVE NON-FEATURE COLUMNS
# ============================================================

excluded_columns = [
    "unit_id",
    "cycle",
    "RUL"
]


# ============================================================
# BASELINE / NON-EDGE FEATURES
# ============================================================

baseline_features = [
    column
    for column in feature_columns
    if column not in excluded_columns
]


print("\n========== BASELINE ==========")

print(
    "Baseline feature count:",
    len(baseline_features)
)


# ============================================================
# FIND EDGE FEATURES
# ============================================================

edge_features = []

for sensor in IMPORTANT_SENSORS:

    possible_features = [
        column
        for column in feature_columns
        if column.startswith(sensor + "_")
    ]

    edge_features.extend(possible_features)


# Remove duplicates
edge_features = list(dict.fromkeys(edge_features))


# Keep only features actually present in dataset
edge_features = [
    column
    for column in edge_features
    if column in feature_columns
]


print("\n========== EDGE FEATURE SET ==========")

print(
    "Edge feature count:",
    len(edge_features)
)

print("\nEdge features:")

for feature in edge_features:
    print(" ", feature)


# ============================================================
# PREPARE BASELINE DATA
# ============================================================

X_train_baseline = train_data[baseline_features]
y_train = train_data["RUL"]

X_test_baseline = test_data[baseline_features]
y_test = test_data["RUL"]


# ============================================================
# BASELINE MODEL
# ============================================================

print("\n========== TRAINING NON-EDGE MODEL ==========")

baseline_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


baseline_start = time.perf_counter()

baseline_model.fit(
    X_train_baseline,
    y_train
)

baseline_training_time = (
    time.perf_counter() - baseline_start
)


print("Non-edge model trained.")


# ============================================================
# BASELINE INFERENCE
# ============================================================

baseline_inference_start = time.perf_counter()

baseline_predictions = baseline_model.predict(
    X_test_baseline
)

baseline_inference_time = (
    time.perf_counter() - baseline_inference_start
)


# ============================================================
# BASELINE METRICS
# ============================================================

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_predictions
    )
)

baseline_r2 = r2_score(
    y_test,
    baseline_predictions
)


# ============================================================
# PREPARE EDGE DATA
# ============================================================

X_train_edge = train_data[edge_features]
X_test_edge = test_data[edge_features]


# ============================================================
# EDGE MODEL
# ============================================================

print("\n========== TRAINING EDGE MODEL ==========")

edge_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


edge_start = time.perf_counter()

edge_model.fit(
    X_train_edge,
    y_train
)

edge_training_time = (
    time.perf_counter() - edge_start
)


print("Edge model trained.")


# ============================================================
# EDGE INFERENCE
# ============================================================

edge_inference_start = time.perf_counter()

edge_predictions = edge_model.predict(
    X_test_edge
)

edge_inference_time = (
    time.perf_counter() - edge_inference_start
)


# ============================================================
# EDGE METRICS
# ============================================================

edge_mae = mean_absolute_error(
    y_test,
    edge_predictions
)

edge_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        edge_predictions
    )
)

edge_r2 = r2_score(
    y_test,
    edge_predictions
)


# ============================================================
# FEATURE REDUCTION
# ============================================================

feature_reduction_percentage = (
    (len(baseline_features) - len(edge_features))
    / len(baseline_features)
) * 100


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n==========================================")
print("EDGE VS NON-EDGE RESULTS")
print("==========================================")


print("\n---------- NON-EDGE ----------")

print(
    "Features:",
    len(baseline_features)
)

print(
    "Training time:",
    round(baseline_training_time, 4),
    "seconds"
)

print(
    "Inference time:",
    round(baseline_inference_time, 4),
    "seconds"
)

print(
    "MAE:",
    round(baseline_mae, 4)
)

print(
    "RMSE:",
    round(baseline_rmse, 4)
)

print(
    "R2:",
    round(baseline_r2, 4)
)


print("\n---------- EDGE ----------")

print(
    "Features:",
    len(edge_features)
)

print(
    "Training time:",
    round(edge_training_time, 4),
    "seconds"
)

print(
    "Inference time:",
    round(edge_inference_time, 4),
    "seconds"
)

print(
    "MAE:",
    round(edge_mae, 4)
)

print(
    "RMSE:",
    round(edge_rmse, 4)
)

print(
    "R2:",
    round(edge_r2, 4)
)


print("\n---------- EDGE REDUCTION ----------")

print(
    "Feature reduction:",
    round(feature_reduction_percentage, 2),
    "%"
)


# ============================================================
# SAVE EXPERIMENT RESULTS
# ============================================================

results = pd.DataFrame(
    [
        {
            "Approach": "Non-Edge",
            "Feature_Count": len(baseline_features),
            "Training_Time_Seconds": baseline_training_time,
            "Inference_Time_Seconds": baseline_inference_time,
            "MAE": baseline_mae,
            "RMSE": baseline_rmse,
            "R2": baseline_r2
        },
        {
            "Approach": "Edge",
            "Feature_Count": len(edge_features),
            "Training_Time_Seconds": edge_training_time,
            "Inference_Time_Seconds": edge_inference_time,
            "MAE": edge_mae,
            "RMSE": edge_rmse,
            "R2": edge_r2
        }
    ]
)


results.to_csv(
    RESULT_PATH,
    index=False
)


# ============================================================
# COMPLETE
# ============================================================

print("\nResults saved to:")
import time
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/processed/train_FD001_features.csv"

MODEL_PATH = "ml/models/random_forest_rul.pkl"
FEATURE_PATH = "ml/models/feature_columns.pkl"

RESULT_PATH = "experiments/results/edge_vs_nonedge_results.csv"


# ============================================================
# EDGE FEATURE SELECTION
# ============================================================

# These are the sensors that were identified earlier as
# highly related to RUL.

IMPORTANT_SENSORS = [
    "sensor_11",
    "sensor_4",
    "sensor_12",
    "sensor_7",
    "sensor_15",
    "sensor_21",
    "sensor_20",
    "sensor_2",
    "sensor_17",
    "sensor_3"
]


# ============================================================
# LOAD DATA
# ============================================================

print("\n==========================================")
print("STEP 22 - EDGE VS NON-EDGE EXPERIMENT")
print("==========================================")

print("\n========== LOADING DATA ==========")

data = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.")
print("Dataset shape:", data.shape)


# ============================================================
# TRAIN / TEST ENGINE SPLIT
# ============================================================

print("\n========== SPLITTING DATA ==========")

all_units = sorted(data["unit_id"].unique())

train_units = all_units[:80]
test_units = all_units[80:]

train_data = data[data["unit_id"].isin(train_units)].copy()
test_data = data[data["unit_id"].isin(test_units)].copy()

print("Total engines:", len(all_units))
print("Training engines:", len(train_units))
print("Testing engines:", len(test_units))

print("Training data:", train_data.shape)
print("Testing data:", test_data.shape)


# ============================================================
# LOAD EXISTING FEATURE LIST
# ============================================================

feature_columns = joblib.load(FEATURE_PATH)

print("\nTotal engineered features:", len(feature_columns))


# ============================================================
# REMOVE NON-FEATURE COLUMNS
# ============================================================

excluded_columns = [
    "unit_id",
    "cycle",
    "RUL"
]


# ============================================================
# BASELINE / NON-EDGE FEATURES
# ============================================================

baseline_features = [
    column
    for column in feature_columns
    if column not in excluded_columns
]


print("\n========== BASELINE ==========")

print(
    "Baseline feature count:",
    len(baseline_features)
)


# ============================================================
# FIND EDGE FEATURES
# ============================================================

edge_features = []

for sensor in IMPORTANT_SENSORS:

    possible_features = [
        column
        for column in feature_columns
        if column.startswith(sensor + "_")
    ]

    edge_features.extend(possible_features)


# Remove duplicates
edge_features = list(dict.fromkeys(edge_features))


# Keep only features actually present in dataset
edge_features = [
    column
    for column in edge_features
    if column in feature_columns
]


print("\n========== EDGE FEATURE SET ==========")

print(
    "Edge feature count:",
    len(edge_features)
)

print("\nEdge features:")

for feature in edge_features:
    print(" ", feature)


# ============================================================
# PREPARE BASELINE DATA
# ============================================================

X_train_baseline = train_data[baseline_features]
y_train = train_data["RUL"]

X_test_baseline = test_data[baseline_features]
y_test = test_data["RUL"]


# ============================================================
# BASELINE MODEL
# ============================================================

print("\n========== TRAINING NON-EDGE MODEL ==========")

baseline_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


baseline_start = time.perf_counter()

baseline_model.fit(
    X_train_baseline,
    y_train
)

baseline_training_time = (
    time.perf_counter() - baseline_start
)


print("Non-edge model trained.")


# ============================================================
# BASELINE INFERENCE
# ============================================================

baseline_inference_start = time.perf_counter()

baseline_predictions = baseline_model.predict(
    X_test_baseline
)

baseline_inference_time = (
    time.perf_counter() - baseline_inference_start
)


# ============================================================
# BASELINE METRICS
# ============================================================

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_predictions
    )
)

baseline_r2 = r2_score(
    y_test,
    baseline_predictions
)


# ============================================================
# PREPARE EDGE DATA
# ============================================================

X_train_edge = train_data[edge_features]
X_test_edge = test_data[edge_features]


# ============================================================
# EDGE MODEL
# ============================================================

print("\n========== TRAINING EDGE MODEL ==========")

edge_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


edge_start = time.perf_counter()

edge_model.fit(
    X_train_edge,
    y_train
)

edge_training_time = (
    time.perf_counter() - edge_start
)


print("Edge model trained.")


# ============================================================
# EDGE INFERENCE
# ============================================================

edge_inference_start = time.perf_counter()

edge_predictions = edge_model.predict(
    X_test_edge
)

edge_inference_time = (
    time.perf_counter() - edge_inference_start
)


# ============================================================
# EDGE METRICS
# ============================================================

edge_mae = mean_absolute_error(
    y_test,
    edge_predictions
)

edge_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        edge_predictions
    )
)

edge_r2 = r2_score(
    y_test,
    edge_predictions
)


# ============================================================
# FEATURE REDUCTION
# ============================================================

feature_reduction_percentage = (
    (len(baseline_features) - len(edge_features))
    / len(baseline_features)
) * 100


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n==========================================")
print("EDGE VS NON-EDGE RESULTS")
print("==========================================")


print("\n---------- NON-EDGE ----------")

print(
    "Features:",
    len(baseline_features)
)

print(
    "Training time:",
    round(baseline_training_time, 4),
    "seconds"
)

print(
    "Inference time:",
    round(baseline_inference_time, 4),
    "seconds"
)

print(
    "MAE:",
    round(baseline_mae, 4)
)

print(
    "RMSE:",
    round(baseline_rmse, 4)
)

print(
    "R2:",
    round(baseline_r2, 4)
)


print("\n---------- EDGE ----------")

print(
    "Features:",
    len(edge_features)
)

print(
    "Training time:",
    round(edge_training_time, 4),
    "seconds"
)

print(
    "Inference time:",
    round(edge_inference_time, 4),
    "seconds"
)

print(
    "MAE:",
    round(edge_mae, 4)
)

print(
    "RMSE:",
    round(edge_rmse, 4)
)

print(
    "R2:",
    round(edge_r2, 4)
)


print("\n---------- EDGE REDUCTION ----------")

print(
    "Feature reduction:",
    round(feature_reduction_percentage, 2),
    "%"
)


# ============================================================
# SAVE EXPERIMENT RESULTS
# ============================================================

results = pd.DataFrame(
    [
        {
            "Approach": "Non-Edge",
            "Feature_Count": len(baseline_features),
            "Training_Time_Seconds": baseline_training_time,
            "Inference_Time_Seconds": baseline_inference_time,
            "MAE": baseline_mae,
            "RMSE": baseline_rmse,
            "R2": baseline_r2
        },
        {
            "Approach": "Edge",
            "Feature_Count": len(edge_features),
            "Training_Time_Seconds": edge_training_time,
            "Inference_Time_Seconds": edge_inference_time,
            "MAE": edge_mae,
            "RMSE": edge_rmse,
            "R2": edge_r2
        }
    ]
)


results.to_csv(
    RESULT_PATH,
    index=False
)


# ============================================================
# COMPLETE
# ============================================================

print("\nResults saved to:")

print(RESULT_PATH)

print("\n==========================================")
print("EDGE VS NON-EDGE EXPERIMENT COMPLETED")
print("==========================================")
print(RESULT_PATH)

print("\n==========================================")
print("EDGE VS NON-EDGE EXPERIMENT COMPLETED")
print("==========================================")