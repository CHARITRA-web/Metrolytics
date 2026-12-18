
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    classification_report
)

from ml.feature_engineering import create_features
from analysis.data_cleaning import clean_data
from visualization.charts import actual_vs_predicted_chart


def train_model():

    # Load dataset
    project_dir = Path(__file__).resolve().parents[1]
    dataset_path = project_dir / "dataset" / "cmrl_hourly_ridership.csv"

    df = pd.read_csv(dataset_path)

    # Clean and sort data
    df = clean_data(df)
    df = df.sort_values(
        ['date', 'hour']
    ).reset_index(drop=True)

    # Feature engineering
    X, y = create_features(df)

    # Train-test split (80:20 chronological)
    split_index = int(len(X) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    print("Training Records:", len(X_train))
    print("Testing Records:", len(X_test))

    # Create Models
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1
        )
    }

    results = {}

    # Train and evaluate both models
    for model_name, model in models.items():

        print(f"\n========== {model_name.upper()} ==========")

        # Train model
        model.fit(X_train, y_train)

        # Training Prediction
        y_train_pred = model.predict(X_train)

        train_score = r2_score(y_train, y_train_pred)

        print("Training R2 Score:", train_score)
        print("Training R2 Percentage:", train_score * 100, "%")

        # Testing Predictions
        predictions = model.predict(X_test)

        # Model evaluation
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        results[model_name] = {
            "MAE": mae,
            "RMSE": rmse,
            "R2 Score": r2
        }

        print("\n========== MODEL EVALUATION ==========")
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2 Score:", r2)
        print("R2 Percentage:", r2 * 100, "%")

        # Actual vs Predicted comparison
        comparison = pd.DataFrame({
            'Actual': y_test.values,
            'Predicted': predictions.round().astype(int)
        })

        print("\n========== ACTUAL VS PREDICTED ==========")
        print(comparison.head(10))

        # Display graph for Random Forest only
        if model_name == "Random Forest":
            actual_vs_predicted_chart(comparison)

            # Confusion Matrix - Crowd Level Classification
            bins = [-1, 5000, 15000, 30000, float('inf')]
            labels = ['Low', 'Medium', 'High', 'Very High']

            actual_crowd = pd.cut(
                y_test, bins=bins, labels=labels
            )

            predicted_crowd = pd.cut(
                predictions, bins=bins, labels=labels
            )

            cm = confusion_matrix(
                actual_crowd,
                predicted_crowd,
                labels=labels
            )

            print("\n========== CONFUSION MATRIX ==========")

            cm_df = pd.DataFrame(
                cm,
                index=labels,
                columns=labels
            )

            print(cm_df)

            print("\n========== CLASSIFICATION REPORT ==========")

            print(classification_report(
                actual_crowd,
                predicted_crowd,
                labels=labels,
                zero_division=0
            ))

        # Save trained model separately
        model_filename = (
            "passenger_model.pkl"
            if model_name == "Random Forest"
            else "extra_trees_model.pkl"
        )

        model_path = Path(__file__).resolve().parent / model_filename

        joblib.dump(model, model_path)

        print("\nModel saved successfully!")
        print("Model Location:", model_path)

    # Final Model Comparison
    print("\n========== MODEL COMPARISON ==========")

    results_df = pd.DataFrame(results).T

    print(results_df)

    # Best model based on R2 Score
    best_model = results_df["R2 Score"].idxmax()

    print("\nBest Performing Model:", best_model)


if __name__ == "__main__":
    train_model()
