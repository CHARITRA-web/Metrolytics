
import pandas as pd

def validate_data(df):

    # Check if dataset is empty
    if df.empty:
        raise ValueError("Dataset is empty!")

    # Check required columns
    required_columns = ['date', 'hour', 'boardings', 'is_partial']

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    # Check missing values
    if df[required_columns].isnull().any().any():
        raise ValueError("Dataset contains missing values!")

    # Check numeric data
    if not pd.api.types.is_numeric_dtype(df['hour']):
        raise ValueError("Hour must be numeric!")

    if not pd.api.types.is_numeric_dtype(df['boardings']):
        raise ValueError("Boardings must be numeric!")

    # Check valid hours
    if not df['hour'].between(0, 23).all():
        raise ValueError("Invalid hour values found!")

    # Check negative passenger counts
    if (df['boardings'] < 0).any():
        raise ValueError("Negative passenger counts found!")

    print("Data validation successful!")

    return df
