from pathlib import Path
import pandas as pd


# Required raw columns for new machine data
REQUIRED_RAW_COLUMNS = [
    "unit_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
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


def validate_input_schema(data):
    """
    Validate whether incoming machine data contains
    the raw columns required by the Edge AI pipeline.
    """

    missing_columns = [
        column
        for column in REQUIRED_RAW_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        return {
            "valid": False,
            "message": "Unsupported input schema.",
            "missing_columns": missing_columns,
        }

    if data.empty:
        return {
            "valid": False,
            "message": "Input dataset is empty.",
            "missing_columns": [],
        }

    # Check required numeric columns
    numeric_columns = [
        column
        for column in REQUIRED_RAW_COLUMNS
        if column not in ["unit_id"]
    ]

    non_numeric_columns = [
        column
        for column in numeric_columns
        if not pd.api.types.is_numeric_dtype(data[column])
    ]

    if non_numeric_columns:
        return {
            "valid": False,
            "message": "Some required columns are not numeric.",
            "non_numeric_columns": non_numeric_columns,
        }

    # Check missing values
    missing_values = {
        column: int(data[column].isna().sum())
        for column in REQUIRED_RAW_COLUMNS
        if data[column].isna().any()
    }

    if missing_values:
        return {
            "valid": False,
            "message": "Input contains missing values.",
            "missing_values": missing_values,
        }

    return {
        "valid": True,
        "message": "Input schema is compatible with the Edge AI pipeline.",
        "rows": len(data),
        "columns": len(data.columns),
    }


def validate_csv(file_path):
    """
    Validate a CSV file supplied as new machine data.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        return {
            "valid": False,
            "message": f"File not found: {file_path}",
        }

    if file_path.suffix.lower() != ".csv":
        return {
            "valid": False,
            "message": "Only CSV files are currently supported.",
        }

    data = pd.read_csv(file_path)

    result = validate_input_schema(data)

    result["file"] = str(file_path)

    return result


if __name__ == "__main__":

    print("Edge AI Input Schema Validator")
    print("--------------------------------")

    print("Required raw columns:")

    for column in REQUIRED_RAW_COLUMNS:
        print(" -", column)