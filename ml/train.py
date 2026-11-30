import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/processed/train_FD001_features.csv"


MODEL_PATH = "ml/models/random_forest_rul.pkl"

FEATURE_PATH = "ml/models/feature_columns.pkl"


# ============================================================
# STEP 1: LOAD DATA
# ============================================================

print("\n========== LOADING DATA ==========")

data = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Shape:", data.shape)


# ============================================================
# STEP 2: SPLIT DATA BY ENGINE
# ============================================================

print("\n========== SPLITTING DATA ==========")

units = data["unit_id"].unique()

train_units, test_units = train_test_split(
    units,
    test_size=0.20,
    random_state=42
)

train_data = data[
    data["unit_id"].isin(train_units)
].copy()

test_data = data[
    data["unit_id"].isin(test_units)
].copy()

print("Total engines:", len(units))
print("Training engines:", len(train_units))
print("Testing engines:", len(test_units))

print("Training data:", train_data.shape)
print("Testing data:", test_data.shape)


# ============================================================
# STEP 3: SELECT INPUT FEATURES
# ============================================================

print("\n========== PREPARING FEATURES ==========")

FEATURE_COLUMNS = [
    column
    for column in data.columns
    if column not in [
        "unit_id",
        "cycle",
        "RUL"
    ]
]

X_train = train_data[FEATURE_COLUMNS]
y_train = train_data["RUL"]

X_test = test_data[FEATURE_COLUMNS]
y_test = test_data["RUL"]

print("Number of input features:", len(FEATURE_COLUMNS))

print("Training feature shape:", X_train.shape)

print("Testing feature shape:", X_test.shape)

print("Target variable: RUL")


# ============================================================
# STEP 4: TRAIN RANDOM FOREST
# ============================================================

print("\n========== TRAINING MODEL ==========")

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

print("Random Forest training completed!")


# ============================================================
# STEP 5: PREDICT RUL
# ============================================================

print("\n========== MAKING PREDICTIONS ==========")

predictions = model.predict(X_test)

print("Predictions generated successfully!")


# ============================================================
# STEP 6: EVALUATE MODEL
# ============================================================

print("\n========== MODEL EVALUATION ==========")

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = mean_squared_error(
    y_test,
    predictions
) ** 0.5

r2 = r2_score(
    y_test,
    predictions
)

print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.4f}")


# ============================================================
# STEP 7: SHOW SAMPLE PREDICTIONS
# ============================================================

print("\n========== SAMPLE PREDICTIONS ==========")

results = pd.DataFrame({
    "Actual_RUL": y_test.values,
    "Predicted_RUL": predictions
})

print(
    results.head(10)
)


# ============================================================
# STEP 8: FEATURE IMPORTANCE
# ============================================================

print("\n========== TOP 15 FEATURES ==========")

importance = pd.DataFrame({
    "feature": FEATURE_COLUMNS,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print(
    importance.head(15).to_string(index=False)
)


# ============================================================
# STEP 9: SAVE MODEL
# ============================================================

print("\n========== SAVING MODEL ==========")

joblib.dump(
    model,
    MODEL_PATH
)

print("Model saved successfully:")
print(MODEL_PATH)


# ============================================================
# STEP 10: SAVE FEATURE LIST
# ============================================================

joblib.dump(
    FEATURE_COLUMNS,
    FEATURE_PATH
)

print("\nFeature list saved successfully:")
print(FEATURE_PATH)


# ============================================================
# COMPLETE
# ============================================================

print("\n==========================================")
print("ML TRAINING PIPELINE COMPLETED")
print("==========================================")