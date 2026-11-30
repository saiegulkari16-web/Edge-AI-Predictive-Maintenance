import pandas as pd


DATA_PATH = "data/raw/cmapss/train_FD001.txt"
OUTPUT_PATH = "data/cleaned/train_FD001_cleaned.csv"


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

    data = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES
    )

    return data


def clean_data(data):

    cleaned_data = data.copy()

    cleaned_data = cleaned_data.dropna(
        axis=1,
        how="all"
    )

    cleaned_data = cleaned_data.drop_duplicates()

    cleaned_data = cleaned_data.reset_index(drop=True)

    return cleaned_data


if __name__ == "__main__":

    print("Loading raw dataset...")

    data = load_data()

    print("Original shape:", data.shape)

    cleaned_data = clean_data(data)

    print("Cleaned shape:", cleaned_data.shape)

    print("\nMissing values after cleaning:")
    print(cleaned_data.isnull().sum())

    print("\nSaving cleaned dataset...")

    cleaned_data.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nCleaned dataset saved to:")
    print(OUTPUT_PATH)