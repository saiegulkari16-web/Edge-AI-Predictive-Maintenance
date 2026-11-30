import pandas as pd


# Location of the raw NASA C-MAPSS training data
DATA_PATH = "data/raw/cmapss/train_FD001.txt"


# Column names according to the C-MAPSS dataset structure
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


def load_data():
    """
    Load the raw NASA C-MAPSS FD001 training dataset.
    """

    data = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES
    )

    return data


if __name__ == "__main__":
    data = load_data()

    print("Dataset loaded successfully!")
    print("Shape:", data.shape)

    print("\nColumn names:")
    print(data.columns.tolist())

    print("\nFirst 5 rows:")
    print(data.head())

    print("\nData types:")
print(data.dtypes)

print("\nMissing values:")
print(data.isnull().sum())

print("\nNumber of unique engines:")
print(data["unit_id"].nunique())

print("\nCycles per engine:")
print(data.groupby("unit_id")["cycle"].max().head(10))