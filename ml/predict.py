import pandas as pd
import joblib


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/processed/train_FD001_features.csv"

MODEL_PATH = "ml/models/random_forest_rul.pkl"

FEATURE_PATH = "ml/models/feature_columns.pkl"


# ============================================================
# LOAD MODEL
# ============================================================

print("\n========== LOADING RUL MODEL ==========")

model = joblib.load(MODEL_PATH)

FEATURE_COLUMNS = joblib.load(FEATURE_PATH)

print("Random Forest model loaded successfully!")
print("Number of features:", len(FEATURE_COLUMNS))


# ============================================================
# RUL PREDICTION FUNCTION
# ============================================================

def predict_rul(row):
    """
    Predict RUL for one machine observation.

    row must contain all features used during model training.
    """

    input_data = pd.DataFrame(
        [row]
    )

    input_data = input_data[FEATURE_COLUMNS]

    prediction = model.predict(
        input_data
    )[0]

    return float(prediction)


# ============================================================
# PREDICT LATEST OBSERVATION OF AN ENGINE
# ============================================================

def predict_latest_rul(unit_id):
    """
    Predict the RUL of the latest available observation
    for a specific engine.
    """

    data = pd.read_csv(DATA_PATH)

    unit_data = data[
        data["unit_id"] == unit_id
    ].copy()

    if unit_data.empty:
        raise ValueError(
            f"Engine {unit_id} was not found in the dataset."
        )

    # Get the latest cycle
    latest_row = unit_data.sort_values(
        "cycle"
    ).iloc[-1]

    # Select only model features
    input_data = latest_row[
        FEATURE_COLUMNS
    ].to_frame().T

    prediction = model.predict(
        input_data
    )[0]

    return {
        "unit_id": int(unit_id),
        "cycle": int(latest_row["cycle"]),
        "predicted_rul": float(prediction)
    }
def predict_cycle_rul(unit_id, cycle):
    data = pd.read_csv(DATA_PATH)

    unit_data = data[
        (data["unit_id"] == unit_id) &
        (data["cycle"] == cycle)
    ].copy()

    if unit_data.empty:
        raise ValueError(
            f"Engine {unit_id} does not have cycle {cycle}."
        )

    input_data = unit_data[FEATURE_COLUMNS]

    prediction = model.predict(input_data)[0]

    return {
        "unit_id": int(unit_id),
        "cycle": int(cycle),
        "predicted_rul": float(prediction)
    }

# ============================================================
# PREDICT RUL TREND FOR AN ENGINE
# ============================================================

def predict_rul_trend(unit_id):
    """
    Predict RUL for every available cycle of a specific engine.
    Used for dashboard trend visualization.
    """

    data = pd.read_csv(DATA_PATH)

    unit_data = data[
        data["unit_id"] == unit_id
    ].copy()

    if unit_data.empty:
        raise ValueError(
            f"Engine {unit_id} was not found in the dataset."
        )

    # Sort observations by cycle
    unit_data = unit_data.sort_values(
        "cycle"
    )

    # Select model features
    input_data = unit_data[
        FEATURE_COLUMNS
    ]

    # Predict RUL for every cycle
    predictions = model.predict(
        input_data
    )

    trend = pd.DataFrame({
        "cycle": unit_data["cycle"].astype(int),
        "predicted_rul": predictions
    })

    return trend
# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("\n========== TESTING RUL PREDICTION ==========")

    result = predict_latest_rul(
        unit_id=1
    )

    print("\nPrediction Result:")
    print("Engine ID:", result["unit_id"])
    print("Latest Cycle:", result["cycle"])
    print(
        "Predicted RUL:",
        round(result["predicted_rul"], 2)
    )

    print("\n========== TESTING RUL TREND ==========")

    trend = predict_rul_trend(
        unit_id=1
    )

    print(trend.head())

    print("\nNumber of cycles:", len(trend))

    print("\nLatest trend values:")
    print(trend.tail())

    print("\n==========================================")
    print("RUL PREDICTION TEST COMPLETED")
    print("==========================================")

print("\n========== TESTING CYCLE RUL ==========")

cycle_result = predict_cycle_rul(
    unit_id=1,
    cycle=50
)

print("Engine ID:", cycle_result["unit_id"])
print("Selected Cycle:", cycle_result["cycle"])
print("Predicted RUL:", round(cycle_result["predicted_rul"], 2))