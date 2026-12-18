
import pandas as pd
import pytest

from TransitPulse.analysis.data_validation import validate_data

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


# =====================================
# DATA VALIDATION TESTS
# =====================================

# Test 1: Valid Dataset
def test_valid_data():

    df = pd.DataFrame({
        "date": ["2026-08-17"],
        "hour": [10],
        "boardings": [500],
        "is_partial": [False]
    })

    result = validate_data(df)

    assert result is not None
    assert len(result) == 1


# Test 2: Invalid Dataset
def test_invalid_data():

    df = pd.DataFrame({
        "date": ["2026-08-17"],
        "hour": [10],
        "boardings": [-500],
        "is_partial": [False]
    })

    with pytest.raises(ValueError):
        validate_data(df)


# Test 3: Missing Values
def test_missing_values():

    df = pd.DataFrame({
        "date": ["2026-08-17"],
        "hour": [10],
        "boardings": [None],
        "is_partial": [False]
    })

    with pytest.raises(ValueError):
        validate_data(df)


# Test 4: Invalid Hour
def test_invalid_hour():

    df = pd.DataFrame({
        "date": ["2026-08-17"],
        "hour": [25],
        "boardings": [500],
        "is_partial": [False]
    })

    with pytest.raises(ValueError):
        validate_data(df)


# Test 5: Duplicate Records
def test_duplicate_data():

    df = pd.DataFrame({
        "date": ["2026-08-17", "2026-08-17"],
        "hour": [10, 10],
        "boardings": [500, 500],
        "is_partial": [False, False]
    })

    result = validate_data(df)

    assert len(result) == 2


# Test 6: Empty Dataset
def test_empty_data():

    df = pd.DataFrame(columns=[
        "date", "hour", "boardings", "is_partial"
    ])

    with pytest.raises(ValueError):
        validate_data(df)


# =====================================
# SAMPLE DATA FOR ANALYSIS TESTS
# =====================================

def sample_analysis_data():

    return pd.DataFrame({
        "date": [
            "2026-08-17",
            "2026-08-17",
            "2026-08-18",
            "2026-08-18"
        ],
        "hour": [8, 9, 8, 9],
        "boardings": [100, 200, 300, 400],
        "is_partial": [False, False, False, False]
    })


# =====================================
# DATA ANALYSIS TESTS
# =====================================

# Test 7: Daily Analysis
def test_daily_analysis():

    df = sample_analysis_data()

    result = daily_analysis(df)

    assert len(result) == 2
    assert result.loc["2026-08-17", "sum"] == 300
    assert result.loc["2026-08-18", "sum"] == 700


# Test 8: Hourly Analysis
def test_hourly_analysis():

    df = sample_analysis_data()

    result = hourly_analysis(df)

    assert result.loc[8, "sum"] == 400
    assert result.loc[9, "sum"] == 600


# Test 9: Peak Hour Analysis
def test_peak_hour_analysis():

    df = sample_analysis_data()

    peak_hour, peak_passengers = peak_hour_analysis(df)

    assert peak_hour == 9
    assert peak_passengers == 600


# Test 10: Weekday vs Weekend
def test_weekday_weekend_analysis():

    df = pd.DataFrame({
        "date": ["2026-08-17", "2026-08-22"],
        "hour": [8, 9],
        "boardings": [100, 300],
        "is_partial": [False, False]
    })

    result = weekday_weekend_analysis(df)

    assert result.loc["Weekday", "sum"] == 100
    assert result.loc["Weekend", "sum"] == 300


# Test 11: Date Wise Analysis
def test_date_wise_analysis():

    df = sample_analysis_data()

    result = date_wise_analysis(df)

    assert result["2026-08-17"] == 300
    assert result["2026-08-18"] == 700


# Test 12: Busiest Day
def test_busiest_day_analysis():

    df = sample_analysis_data()

    busiest_day, max_passengers = busiest_day_analysis(df)

    assert busiest_day == "2026-08-18"
    assert max_passengers == 700


# Test 13: Lowest Day
def test_lowest_day_analysis():

    df = sample_analysis_data()

    lowest_day, min_passengers = lowest_day_analysis(df)

    assert lowest_day == "2026-08-17"
    assert min_passengers == 300


# Test 14: Analysis Summary
def test_generate_analysis_summary(capsys):

    df = sample_analysis_data()

    generate_analysis_summary(df)

    captured = capsys.readouterr()

    assert "Total Passengers: 1000" in captured.out
    assert "Average Passengers: 250.0" in captured.out
    assert "Total Operating Days: 2" in captured.out

# Test 15: Daily Analysis with Empty Dataset
def test_daily_analysis_empty():

    df = pd.DataFrame(columns=[
        "date", "hour", "boardings", "is_partial"
    ])

    result = daily_analysis(df)

    assert result.empty
    assert list(result.columns) == [
        "mean", "max", "min", "sum"
    ]

# Test 16: Daily Analysis with Single Row
def test_daily_analysis_single_row():

    df = pd.DataFrame({
        "date": ["2026-08-17"],
        "hour": [10],
        "boardings": [500],
        "is_partial": [False]
    })

    result = daily_analysis(df)

    assert len(result) == 1
    assert result.loc["2026-08-17", "mean"] == 500
    assert result.loc["2026-08-17", "max"] == 500
    assert result.loc["2026-08-17", "min"] == 500
    assert result.loc["2026-08-17", "sum"] == 500


# Test 17: Same Passenger Count on Multiple Days
def test_daily_analysis_same_passengers():

    df = pd.DataFrame({
        "date": [
            "2026-08-17",
            "2026-08-18",
            "2026-08-19"
        ],
        "hour": [8, 8, 8],
        "boardings": [500, 500, 500],
        "is_partial": [False, False, False]
    })

    result = daily_analysis(df)

    assert len(result) == 3
    assert result["mean"].tolist() == [500, 500, 500]
    assert result["max"].tolist() == [500, 500, 500]
    assert result["min"].tolist() == [500, 500, 500]
    assert result["sum"].tolist() == [500, 500, 500]
