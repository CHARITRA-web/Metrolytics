
import matplotlib.pyplot as plt
import seaborn as sns

def daily_passenger_chart(daily_stats):

    plt.figure(figsize=(12, 5))

    plt.plot(
        daily_stats.index,
        daily_stats['sum'],
        marker='o'
    )

    plt.title('Daily Passenger Traffic')
    plt.xlabel('Date')
    plt.ylabel('Total Passengers')

    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.show()

def hourly_passenger_chart(hourly_stats):

    plt.figure(figsize=(12, 5))

    plt.plot(
        hourly_stats.index,
        hourly_stats['sum'],
        marker='o',
        color='orange'
    )

    plt.title('Hourly Passenger Traffic')
    plt.xlabel('Hour of the Day')
    plt.ylabel('Total Passengers')

    plt.xticks(range(0, 24))
    plt.grid(True)

    plt.tight_layout()
    plt.show()

def peak_hour_chart(hourly_stats):

    plt.figure(figsize=(12, 5))

    plt.bar(
        hourly_stats.index,
        hourly_stats['sum'],
        color='skyblue'
    )

    plt.title('Peak Hour Passenger Traffic')
    plt.xlabel('Hour of the Day')
    plt.ylabel('Total Passengers')

    plt.xticks(range(0, 24))
    plt.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.show()

    #weekday vs weekend chart

def weekday_weekend_chart(day_comparison):

    plt.figure(figsize=(8, 5))

    plt.bar(
        day_comparison.index,
        day_comparison['sum'],
        color=['steelblue', 'orange']
    )

    plt.title('Weekday vs Weekend Passenger Traffic')
    plt.xlabel('Day Type')
    plt.ylabel('Total Passengers')

    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()
#heatmap of passenger traffic by hour and day of the week 
def passenger_heatmap(df):
#create a pivot table with days of the week as rows and hours as columns 
    pivot_data = df.pivot_table(
        index = 'date',
        columns = 'hour',
        values = 'boardings',
        aggfunc = 'sum',
    )

    plt.figure(figsize=(16, 8))

    sns.heatmap(
        pivot_data,
        cmap='YlOrRd',
        linewidths=0.3
    )

    plt.title('Passenger Traffic Heatmap')
    plt.xlabel('Hour of the Day')
    plt.ylabel('Date')

    plt.tight_layout()
    plt.show()

    #actual vs predicated chart 
def actual_vs_predicted_chart(comparison):

    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 6))

    plt.plot(
        comparison['Actual'].values,
        label='Actual Passengers',
        marker='o'
    )

    plt.plot(
        comparison['Predicted'].values,
        label='Predicted Passengers',
        marker='o'
    )

    plt.title('Actual vs Predicted Passenger Count')
    plt.xlabel('Testing Records')
    plt.ylabel('Passenger Count')

    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

