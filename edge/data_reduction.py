import pandas as pd


INPUT_PATH = "data/cleaned/train_FD001_cleaned.csv"
OUTPUT_PATH = "data/processed/train_FD001_edge_processed.csv"


CONSTANT_SENSORS = [
    "sensor_1",
    "sensor_5",
    "sensor_10",
    "sensor_16",
    "sensor_18",
    "sensor_19",
]


# Load cleaned data
data = pd.read_csv(INPUT_PATH)


# Calculate maximum cycle for each engine
max_cycle = data.groupby("unit_id")["cycle"].transform("max")


# Calculate Remaining Useful Life
data["RUL"] = max_cycle - data["cycle"]


print("Dataset shape after RUL calculation:")
print(data.shape)


# Remove constant sensors
processed_data = data.drop(
    columns=CONSTANT_SENSORS
)


print("\nProcessed dataset shape:")
print(processed_data.shape)


print("\nRemoved sensors:")
print(CONSTANT_SENSORS)


print("\nRUL column present:")
print("RUL" in processed_data.columns)


# Save
processed_data.to_csv(
    OUTPUT_PATH,
    index=False
)


print("\nEdge-processed dataset saved to:")
print(OUTPUT_PATH)