import pandas as pd


DATA_PATH = "data/cleaned/train_FD001_cleaned.csv"


# Load cleaned data
data = pd.read_csv(DATA_PATH)


# Calculate maximum cycle for each engine
max_cycle = data.groupby("unit_id")["cycle"].transform("max")


# Calculate Remaining Useful Life
data["RUL"] = max_cycle - data["cycle"]


# Sensor columns
sensor_columns = [
    f"sensor_{i}"
    for i in range(1, 22)
]


# Calculate correlation between each sensor and RUL
correlations = data[sensor_columns + ["RUL"]].corr()["RUL"]


# Remove RUL itself
correlations = correlations.drop("RUL")


# Sort by absolute correlation
correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
)


print("\n========== SENSOR vs RUL CORRELATION ==========\n")

print(correlations)


print("\n========== MOST RELATED SENSORS ==========\n")

print(correlations.head(10))