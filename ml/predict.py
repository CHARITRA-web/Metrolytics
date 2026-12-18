
import pandas as pd
import joblib

from pathlib import Path

from TransitPulse.ml.feature_engineering import create_features
from TransitPulse.analysis.data_cleaning import clean_data


def predict_passengers():

    # Project paths
    project_dir = Path(__file__).resolve().parents[1]
    dataset_path = project_dir / "dataset" / "cmrl_hourly_ridership.csv"
    model_path = Path(__file__).resolve().parent / "passenger_model.pkl"

    # Load historical dataset
    df = pd.read_csv(dataset_path)
    df = clean_data(df)

    # Load trained model
    model = joblib.load(model_path)

    # Get prediction date
    prediction_date = input(
        "\nEnter prediction date (YYYY-MM-DD): "
    )

    prediction_date = pd.to_datetime(
        prediction_date,
        errors="raise"
    )

    # Use hours available in historical dataset
    hours = sorted(df['hour'].unique())

    # Create future prediction data
    future_data = pd.DataFrame({
        'date': [prediction_date] * len(hours),
        'hour': hours,
        'boardings': [0] * len(hours),
        'is_partial': [False] * len(hours)
    })

    # Feature engineering
    X_future, _ = create_features(future_data)

    # Predict passengers
    predictions = model.predict(X_future)

    # Display results
    results = pd.DataFrame({
        'hour': hours,
        'predicted_passengers': predictions.round().astype(int)
    })

    print("\n========== PASSENGER PREDICTION ==========")
    print("Prediction Date:", prediction_date.date())
    print(results.to_string(index=False))

    print(
        "\nTotal Predicted Passengers:",
        round(predictions.sum())
    )


if __name__ == "__main__":
    predict_passengers()
