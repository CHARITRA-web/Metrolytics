
import pandas as pd

from TransitPulse.ml.feature_engineering import create_features
from TransitPulse.analysis.data_cleaning import clean_data

df = pd.read_csv(
    "TransitPulse/dataset/cmrl_hourly_ridership.csv"
)

df = clean_data(df)

X, y = create_features(df)

print("\nML Features:")
print(X.head())

print("\nTarget:")
print(y.head())

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)
