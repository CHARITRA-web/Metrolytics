
import pandas as pd
from pathlib import Path

# Data Processing
from TransitPulse.analysis.data_cleaning import clean_data
from TransitPulse.analysis.data_validation import validate_data
from TransitPulse.analysis.data_quality import generate_quality_report

# Data Analysis
from TransitPulse.analysis.data_analysis import (
    daily_analysis,
    hourly_analysis,
    peak_hour_analysis,
    weekday_weekend_analysis,
    date_wise_analysis,
    busiest_day_analysis,
    lowest_day_analysis,
    generate_analysis_summary
)

# Visualizations
from TransitPulse.visualization.charts import (
    daily_passenger_chart,
    hourly_passenger_chart,
    peak_hour_chart,
    weekday_weekend_chart,
    passenger_heatmap
)

# Machine Learning
from TransitPulse.ml.train_model import train_model
from TransitPulse.ml.predict import predict_passengers


def main():

    print("\n========================================")
    print("       WELCOME TO TRANSITPULSE")
    print(" Public Transport Passenger Analytics")
    print("========================================")

    # Load Dataset
    project_dir = Path(__file__).resolve().parent
    dataset_path = project_dir / "dataset" / "cmrl_hourly_ridership.csv"

    df = pd.read_csv(dataset_path)

    print("\nDataset Loaded Successfully!")

    # Data Validation
    df = validate_data(df)

    # Data Quality Report
    print("\n========== DATA QUALITY REPORT ==========")
    generate_quality_report(df)

    # Data Cleaning
    df = clean_data(df)

    print("\n========== CLEANED DATASET ==========")
    print(df.head())
    print("Cleaned Dataset Shape:", df.shape)

    # Daily Analysis
    daily_stats = daily_analysis(df)
    print("\n========== DAILY ANALYSIS ==========")
    print(daily_stats)

    # Hourly Analysis
    hourly_stats = hourly_analysis(df)
    print("\n========== HOURLY ANALYSIS ==========")
    print(hourly_stats)

    # Peak Hour Analysis
    peak_hour, peak_passengers = peak_hour_analysis(df)
    print("\nPeak Hour:", peak_hour)
    print("Peak Hour Passengers:", peak_passengers)

    # Weekday vs Weekend Analysis
    day_comparison = weekday_weekend_analysis(df)
    print("\n========== WEEKDAY VS WEEKEND ==========")
    print(day_comparison)

    # Date-wise Analysis
    date_stats = date_wise_analysis(df)
    print("\n========== DATE-WISE ANALYSIS ==========")
    print(date_stats)

    # Busiest Day
    busiest_day, max_passengers = busiest_day_analysis(df)
    print("\nBusiest Date:", busiest_day)
    print("Maximum Passengers:", max_passengers)

    # Lowest Day
    lowest_day, min_passengers = lowest_day_analysis(df)
    print("\nLowest Date:", lowest_day)
    print("Minimum Passengers:", min_passengers)

    # Overall Summary
    print("\n========== OVERALL ANALYSIS SUMMARY ==========")
    generate_analysis_summary(df)

    # Data Visualizations
    print("\n========== DATA VISUALIZATIONS ==========")

    daily_passenger_chart(daily_stats)
    hourly_passenger_chart(hourly_stats)
    peak_hour_chart(hourly_stats)
    weekday_weekend_chart(day_comparison)
    passenger_heatmap(df)

    # Machine Learning Training
    print("\n========== MACHINE LEARNING ==========")
    train_model()

    # Passenger Prediction
    print("\n========== PASSENGER PREDICTION ==========")
    predict_passengers()

    print("\n========================================")
    print("    TRANSITPULSE COMPLETED SUCCESSFULLY")
    print("========================================")


if __name__ == "__main__":
    main()
