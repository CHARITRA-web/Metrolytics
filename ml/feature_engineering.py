
import pandas as pd
import numpy as np


def create_features(df):

    data = df.copy()

    # Convert date into datetime
    data['date'] = pd.to_datetime(data['date'])

    # Extract date features
    data['day'] = data['date'].dt.day
    data['day_of_week'] = data['date'].dt.dayofweek
    data['month'] = data['date'].dt.month

    # Weekend identification
    data['is_weekend'] = (
        data['day_of_week'] >= 5
    ).astype(int)

    # Cyclical hour features
    data['hour_sin'] = np.sin(
        2 * np.pi * data['hour'] / 24
    )

    data['hour_cos'] = np.cos(
        2 * np.pi * data['hour'] / 24
    )

    # Input features
    X = data[
        [
            'hour',
            'day',
            'day_of_week',
            'month',
            'is_weekend',
            'hour_sin',
            'hour_cos'
        ]
    ]

    # Target variable
    y = data['boardings']

    return X, y
