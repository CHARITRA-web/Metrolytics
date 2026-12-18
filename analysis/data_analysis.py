
import pandas as pd


def daily_analysis(df):

    daily_stats = df.groupby('date')['boardings'].agg(
        ['mean', 'max', 'min', 'sum']
    )

    return daily_stats
def hourly_analysis(df):
    hourly_stats = df.groupby('hour')['boardings'].agg(
        ['mean', 'max', 'min', 'sum']
    )

    return hourly_stats
def peak_hour_analysis(df):

    hourly_stats = df.groupby('hour')['boardings'].sum()

    peak_hour = hourly_stats.idxmax()
    peak_passengers = hourly_stats.max()

    print("\n========== PEAK HOUR ANALYSIS ==========")
    print("Peak Hour:", peak_hour)
    print("Total Passengers:", peak_passengers)

    return peak_hour, peak_passengers

def weekday_weekend_analysis(df):

    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])

    df['day_type'] = df['date'].dt.dayofweek.apply(
        lambda day: 'Weekend' if day >= 5 else 'Weekday'
    )

    result = df.groupby('day_type')['boardings'].agg(
        ['mean', 'max', 'min', 'sum']
    )

    return result
def date_wise_analysis(df):

    date_stats = df.groupby("date")["boardings"].sum()

    return date_stats
def busiest_day_analysis(df):

    daily_passengers = df.groupby("date")["boardings"].sum()

    busiest_day = daily_passengers.idxmax()
    max_passengers = daily_passengers.max()

    return busiest_day, max_passengers
def lowest_day_analysis(df):

    daily_passengers = df.groupby("date")["boardings"].sum()

    lowest_day = daily_passengers.idxmin()
    min_passengers = daily_passengers.min()

    return lowest_day, min_passengers
def generate_analysis_summary(df):

    print("\n========== ANALYSIS SUMMARY ==========")

    print("Total Passengers:", df["boardings"].sum())
    print("Average Passengers:", df["boardings"].mean())
    print("Highest Passenger Count:", df["boardings"].max())
    print("Lowest Passenger Count:", df["boardings"].min())
    print("Total Operating Days:", df["date"].nunique())