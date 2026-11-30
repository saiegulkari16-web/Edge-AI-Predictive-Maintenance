import pandas as pd


INPUT_PATH = "data/processed/train_FD001_edge_processed.csv"
OUTPUT_PATH = "data/processed/train_FD001_features.csv"


# Sensors remaining after edge filtering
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


# Load edge-processed data
data = pd.read_csv(INPUT_PATH)

print("Input dataset shape:")
print(data.shape)


# Sort by machine and time
data = data.sort_values(
    ["unit_id", "cycle"]
).reset_index(drop=True)


# Create rolling features
for sensor in SENSOR_COLUMNS:

    # 5-cycle moving average
    data[f"{sensor}_rolling_mean"] = (
        data.groupby("unit_id")[sensor]
        .transform(
            lambda x: x.rolling(
                window=5,
                min_periods=1
            ).mean()
        )
    )

    # 5-cycle moving standard deviation
    data[f"{sensor}_rolling_std"] = (
        data.groupby("unit_id")[sensor]
        .transform(
            lambda x: x.rolling(
                window=5,
                min_periods=1
            ).std()
        )
    )


# The first value of rolling standard deviation can be NaN.
# Replace those with zero.
rolling_std_columns = [
    column
    for column in data.columns
    if column.endswith("_rolling_std")
]

data[rolling_std_columns] = data[
    rolling_std_columns
].fillna(0)


print("\nFeature-engineered dataset shape:")
print(data.shape)


print("\nNew feature examples:")
print(
    data[
        [
            "unit_id",
            "cycle",
            "sensor_11",
            "sensor_11_rolling_mean",
            "sensor_11_rolling_std",
            "RUL"
        ]
    ].head(10)
)


# Save
data.to_csv(
    OUTPUT_PATH,
    index=False
)


print("\nFeature-engineered dataset saved to:")
print(OUTPUT_PATH)