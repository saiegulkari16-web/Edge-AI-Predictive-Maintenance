import pandas as pd


DATA_PATH = "data/cleaned/train_FD001_cleaned.csv"

data = pd.read_csv(DATA_PATH)

sensor_columns = [
    f"sensor_{i}"
    for i in range(1, 22)
]


# Create a summary for every sensor
summary = pd.DataFrame({
    "unique_values": data[sensor_columns].nunique(),
    "standard_deviation": data[sensor_columns].std(),
    "minimum": data[sensor_columns].min(),
    "maximum": data[sensor_columns].max()
})


print("\n========== SENSOR ANALYSIS ==========\n")

print(summary)

print("\n========== SENSORS WITH LOW VARIATION ==========\n")

print(
    summary.sort_values("standard_deviation").head(10)
)

print("\n========== SENSORS WITH HIGH VARIATION ==========\n")

print(
    summary.sort_values(
        "standard_deviation",
        ascending=False
    ).head(10)
)
