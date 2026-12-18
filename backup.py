
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("Welcome to TransitPulse!")
print("Public Transport Passenger Data Analytics System")

df = pd.read_csv("TransitPulse/dataset/cmrl_hourly_ridership.csv")
print(df.head())
print(df.tail())
print(df.shape)
print(df.columns)
print(df.info())
print(df.describe())
#find missing value 
print("missing values:")
print(df.isnull().sum())
#duplicated 
print("duplicate rows:")
print(df.duplicated().sum())
# data types 
print("data types:")
print(df.dtypes)

#convert date columns into datetime 
df['date']=pd.to_datetime(df['date'])
print("update data types:")
print(df.dtypes)

# check partial records 
print("partial records:")
print(df['is_partial'].value_counts())


# filter complete records 
df =df[df['is_partial']== False]

print("dataset after removing partial records:")
print(df.shape)

#check invalid boarding 
print("Negative boarding:")
print(df[df['boardings']<0])

#check invalid hours
print("Invalid hours:")
print(df[(df['hour']<0)|(df['hour']>23)])

#check data range 
print("Data range:")
print(df['date'].min(),df['date'].max())

#check final dataset 
print("Final dataset shape:")
print(df.shape)

#hourly passenger analysis 
hourly_analysis = df.groupby('hour')['boardings'].agg(
    ['mean','max','min','sum']
)
print("hourly passenger analysis:")
print(hourly_analysis)

#peak hour 
peak_hour = hourly_analysis['mean'].idxmax()
print("peak hour:",peak_hour)
print("average boarding:",hourly_analysis.loc[peak_hour,'mean'])
 
# Daily passenger analysis

daily_analysis = df.groupby('date')['boardings'].agg(
    ['mean', 'max', 'min', 'sum']
)

print("\nDaily Passenger Analysis:")
print(daily_analysis)

# Busiest day
busiest_day = daily_analysis['sum'].idxmax()

print("\nBusiest Date:", busiest_day)
print("Total Boardings:", daily_analysis.loc[busiest_day, 'sum'])

# Weekday vs Weekend Analysis

df['day_name'] = df['date'].dt.day_name()

df['day_type'] = np.where(
    df['date'].dt.dayofweek >= 5,
    'Weekend',
    'Weekday'
)

day_analysis = df.groupby('day_type')['boardings'].agg(
    ['mean', 'sum', 'count']
)

print("\nWeekday vs Weekend Analysis:")
print(day_analysis)

# Day-wise passenger analysis

daywise_analysis = df.groupby('day_name')['boardings'].mean()

# Arrange days in correct order
day_order = [
    'Monday', 'Tuesday', 'Wednesday',
    'Thursday', 'Friday', 'Saturday', 'Sunday'
]

daywise_analysis = daywise_analysis.reindex(day_order)

print("\nDay-wise Average Passenger Analysis:")
print(daywise_analysis)

# Highest demand day
print("\nHighest Demand Day:", daywise_analysis.idxmax())

# Daily Passenger Trend Visualization

daily_trend = df.groupby('date')['boardings'].sum()

plt.figure(figsize=(12, 6))

plt.plot(
    daily_trend.index,
    daily_trend.values,
    marker='o'
)

plt.title("Daily Public Transport Passenger Trend")
plt.xlabel("Date")
plt.ylabel("Total Passenger Boardings")

plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.show()

# Hourly Passenger Trend

hourly_trend = df.groupby('hour')['boardings'].mean()

plt.figure(figsize=(12, 6))

plt.bar(hourly_trend.index, hourly_trend.values)

plt.title("Average Hourly Passenger Demand")
plt.xlabel("Hour of Day")
plt.ylabel("Average Boardings")

plt.xticks(range(24))
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()
# Weekday vs Weekend Visualization

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x='day_type',
    y='boardings',
    estimator='mean'
)

plt.title("Weekday vs Weekend Passenger Demand")
plt.xlabel("Day Type")
plt.ylabel("Average Passenger Boardings")

plt.tight_layout()
plt.show()

# Day-wise Passenger Demand

plt.figure(figsize=(12, 6))

sns.barplot(
    x=daywise_analysis.index,
    y=daywise_analysis.values
)

plt.title("Average Passenger Demand by Day")
plt.xlabel("Day of Week")
plt.ylabel("Average Boardings")

plt.xticks(rotation=45)
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()

# Rush Hour Analysis

bins = [0, 6, 10, 16, 20, 24]

labels = [
    'Late Night',
    'Morning',
    'Afternoon',
    'Evening',
    'Night'
]

df['time_slot'] = pd.cut(
    df['hour'],
    bins=bins,
    labels=labels,
    right=False
)

# Analyze passenger demand by time slot

rush_hour = df.groupby('time_slot', observed=True)['boardings'].agg(
    ['mean', 'max', 'sum']
)

print("\nRush Hour Analysis:")
print(rush_hour)

# Identify highest demand period

peak_period = rush_hour['mean'].idxmax()

print("\nHighest Demand Period:", peak_period)
print("Average Boardings:", rush_hour.loc[peak_period, 'mean'])

# Rush Hour Visualization

plt.figure(figsize=(10, 6))

sns.barplot(
    x=rush_hour.index,
    y=rush_hour['mean']
)

plt.title("Passenger Demand by Time Slot")
plt.xlabel("Time Period")
plt.ylabel("Average Passenger Boardings")

plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# Crowd Level Classification

low_threshold = df['boardings'].quantile(0.33)
high_threshold = df['boardings'].quantile(0.66)

def classify_crowd(boardings):
    if boardings <= low_threshold:
        return 'Low'
    elif boardings <= high_threshold:
        return 'Medium'
    else:
        return 'High'

df['crowd_level'] = df['boardings'].apply(classify_crowd)

print("\nCrowd Level Distribution:")
print(df['crowd_level'].value_counts())

print("\nCrowd Level Percentage:")
print(df['crowd_level'].value_counts(normalize=True) * 100)

# Crowd Level Distribution

crowd_counts = df['crowd_level'].value_counts().reindex(
    ['Low', 'Medium', 'High']
)

plt.figure(figsize=(8, 6))

plt.pie(
    crowd_counts,
    labels=crowd_counts.index,
    autopct='%1.1f%%',
    startangle=90
)

plt.title("Passenger Crowd Level Distribution")
plt.tight_layout()
plt.show()

# Passenger Demand Heatmap

heatmap_data = df.pivot_table(
    index='date',
    columns='hour',
    values='boardings',
    aggfunc='mean'
)

plt.figure(figsize=(16, 8))

sns.heatmap(
    heatmap_data,
    cmap='YlOrRd',
    linewidths=0.3
)

plt.title("Passenger Demand by Date and Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Date")

plt.tight_layout()
plt.show()

# Outlier Detection using IQR

Q1 = df['boardings'].quantile(0.25)
Q3 = df['boardings'].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df['boardings'] < lower_limit) |
    (df['boardings'] > upper_limit)
]

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)

print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

print("\nTotal Outliers:", len(outliers))
print(outliers[['date', 'hour', 'boardings']])

# Outlier Visualization using Boxplot

plt.figure(figsize=(10, 5))

sns.boxplot(x=df['boardings'])

plt.title("Passenger Boarding Outlier Detection")
plt.xlabel("Passenger Boardings")

plt.tight_layout()
plt.show()


# ==========================================
# 9. OUTLIER DETECTION USING IQR METHOD
# ==========================================

print("\n--- IQR OUTLIER ANALYSIS ---")

# Calculate Q1 and Q3
Q1 = df['boardings'].quantile(0.25)
Q3 = df['boardings'].quantile(0.75)

# Calculate IQR
IQR = Q3 - Q1

# Calculate Lower and Upper Bound
lower_bound = Q1 - (1.5 * IQR)
upper_bound = Q3 + (1.5 * IQR)

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)

print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)

# Identify Outliers
outliers = df[
    (df['boardings'] < lower_bound) |
    (df['boardings'] > upper_bound)
]

print("Total Outliers:", len(outliers))


# ==========================================
# 10. OUTLIER VISUALIZATION
# ==========================================

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.scatter(
    outliers['date'],
    outliers['boardings'],
    color='red',
    label='Outliers'
)

plt.title('Outlier Distribution in Passenger Data')
plt.xlabel('Date')
plt.ylabel('Passenger Boardings')

plt.xticks(rotation=45)
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# ==========================================
# 11. OUTLIER INVESTIGATION
# ==========================================

print("\n--- OUTLIER INVESTIGATION ---")

outlier_records = outliers[
    ['date', 'hour', 'boardings']
].sort_values(
    by='boardings',
    ascending=False
)

print(outlier_records)


# ==========================================
# 12. HOURLY AVERAGE PASSENGER TREND
# ==========================================

print("\n--- HOURLY AVERAGE PASSENGER TREND ---")

hourly_avg = df.groupby('hour')['boardings'].mean()

plt.figure(figsize=(12, 5))

plt.plot(
    hourly_avg.index,
    hourly_avg.values,
    marker='o',
    linewidth=2,
    label='Average Passengers'
)

plt.title('Hourly Average Passenger Trend')
plt.xlabel('Hour of the Day')
plt.ylabel('Average Passenger Boardings')

plt.xticks(range(0, 24))
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# ==========================================
# 13. HOURLY TOTAL PASSENGER COUNT
# ==========================================

print("\n--- HOURLY TOTAL PASSENGER COUNT ---")

hourly_total = df.groupby('hour')['boardings'].sum()

plt.figure(figsize=(12, 5))

plt.bar(
    hourly_total.index,
    hourly_total.values,
    label='Total Passengers'
)

plt.title('Total Passenger Count by Hour')
plt.xlabel('Hour of the Day')
plt.ylabel('Total Passenger Boardings')

plt.xticks(range(0, 24))
plt.grid(axis='y')
plt.legend()
plt.tight_layout()
plt.show()


# ==========================================
# 14. TOP 5 PEAK HOURS ANALYSIS
# ==========================================

print("\n--- TOP 5 PEAK HOURS ---")

top_peak_hours = hourly_avg.sort_values(
    ascending=False
).head(5)

print(top_peak_hours)

plt.figure(figsize=(10, 5))

plt.bar(
    top_peak_hours.index,
    top_peak_hours.values,
    label='Top 5 Peak Hours'
)

plt.title('Top 5 Peak Hours in Public Transport')
plt.xlabel('Hour of the Day')
plt.ylabel('Average Passenger Boardings')

plt.xticks(top_peak_hours.index)
plt.grid(axis='y')
plt.legend()
plt.tight_layout()
plt.show()


# ==========================================
# 15. WEEKDAY VS WEEKEND VISUALIZATION
# ==========================================

print("\n--- WEEKDAY VS WEEKEND VISUALIZATION ---")

# Calculate average passenger count
day_comparison = df.groupby('day_type')['boardings'].mean()

plt.figure(figsize=(8, 5))

plt.bar(
    day_comparison.index,
    day_comparison.values
)

plt.title('Weekday vs Weekend Passenger Analysis')
plt.xlabel('Day Type')
plt.ylabel('Average Passenger Boardings')

plt.grid(axis='y')
plt.tight_layout()
plt.show()


# Compare total passengers

day_total = df.groupby('day_type')['boardings'].sum()

plt.figure(figsize=(8, 5))

plt.bar(
    day_total.index,
    day_total.values
)

plt.title('Total Weekday vs Weekend Passengers')
plt.xlabel('Day Type')
plt.ylabel('Total Passenger Boardings')

plt.grid(axis='y')
plt.tight_layout()
plt.show()



# ==========================================
# 16. DAY-WISE PASSENGER VISUALIZATION
# ==========================================

print("\n--- DAY-WISE PASSENGER VISUALIZATION ---")

# Extract day names from date
df['day_name'] = df['date'].dt.day_name()

# Calculate average passengers for each day
day_avg = df.groupby('day_name')['boardings'].mean()

# Arrange days in correct order
days_order = [
    'Monday', 'Tuesday', 'Wednesday',
    'Thursday', 'Friday', 'Saturday', 'Sunday'
]

day_avg = day_avg.reindex(days_order)

print(day_avg)

# Create Bar Chart
plt.figure(figsize=(11, 5))

plt.bar(day_avg.index, day_avg.values)

plt.title('Average Passenger Demand by Day')
plt.xlabel('Days of the Week')
plt.ylabel('Average Passenger Boardings')

plt.xticks(rotation=30)
plt.grid(axis='y')
plt.tight_layout()
plt.show()


# ==========================================
# 17. PASSENGER TRAFFIC HEATMAP
# ==========================================

print("\n--- PASSENGER TRAFFIC HEATMAP ---")

# Create date-hour passenger table
heatmap_data = df.pivot_table(
    index='date',
    columns='hour',
    values='boardings',
    aggfunc='mean'
)

# Create Heatmap
plt.figure(figsize=(16, 8))

sns.heatmap(
    heatmap_data,
    cmap='YlOrRd',
    linewidths=0.3,
    cbar_kws={'label': 'Passenger Boardings'}
)

plt.title('Passenger Traffic Heatmap')
plt.xlabel('Hour of the Day')
plt.ylabel('Date')

plt.tight_layout()
plt.show()


# ==========================================
# 18. ADVANCED DATA INSIGHTS
# ==========================================

print("\n--- TRANSITPULSE ADVANCED INSIGHTS ---")

# 1. Busiest Date
daily_total = df.groupby('date')['boardings'].sum()

busiest_date = daily_total.idxmax()
highest_daily_passengers = daily_total.max()

print("\nBusiest Date:", busiest_date)
print("Total Passengers:", highest_daily_passengers)


# 2. Peak Hour
hourly_avg = df.groupby('hour')['boardings'].mean()

peak_hour = hourly_avg.idxmax()
peak_hour_average = hourly_avg.max()

print("\nPeak Hour:", peak_hour)
print("Average Passengers:", peak_hour_average)


# 3. Highest Demand Day
df['day_name'] = df['date'].dt.day_name()

day_avg = df.groupby('day_name')['boardings'].mean()

highest_demand_day = day_avg.idxmax()

print("\nHighest Demand Day:", highest_demand_day)
print("Average Passengers:", day_avg.max())


# 4. Weekday vs Weekend Comparison
df['day_type'] = df['date'].dt.dayofweek.apply(
    lambda x: 'Weekday' if x < 5 else 'Weekend'
)

day_comparison = df.groupby('day_type')['boardings'].mean()

print("\nWeekday vs Weekend:")
print(day_comparison)


# 5. Top 5 Busiest Hours
top_5_hours = hourly_avg.sort_values(
    ascending=False
).head(5)

print("\nTop 5 Busiest Hours:")
print(top_5_hours)


# 6. Highest Passenger Count
highest_count = df['boardings'].max()

highest_record = df.loc[
    df['boardings'].idxmax()
]

print("\nHighest Passenger Count:", highest_count)
print("Date:", highest_record['date'])
print("Hour:", highest_record['hour'])


# 7. Overall Project Summary
print("\n--- PROJECT SUMMARY ---")

print("Total Records:", len(df))
print("Total Passenger Boardings:", df['boardings'].sum())
print("Average Passenger Boardings:", df['boardings'].mean())
print("Maximum Passenger Count:", highest_count)
print("Minimum Passenger Count:", df['boardings'].min())



# ==========================================
# 19. TRANSITPULSE ANALYTICS DASHBOARD
# ==========================================

print("\n--- TRANSITPULSE ANALYTICS DASHBOARD ---")

# Prepare dashboard data

daily_total = df.groupby('date')['boardings'].sum()

hourly_avg = df.groupby('hour')['boardings'].mean()

day_comparison = df.groupby('day_type')['boardings'].mean()

heatmap_data = df.pivot_table(
    index='date',
    columns='hour',
    values='boardings',
    aggfunc='mean'
)


# Create dashboard layout

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

fig.suptitle(
    'TRANSITPULSE - PUBLIC TRANSPORT ANALYTICS DASHBOARD',
    fontsize=16,
    fontweight='bold'
)


# 1. Daily Passenger Trend

axes[0, 0].plot(
    daily_total.index,
    daily_total.values,
    marker='o'
)

axes[0, 0].set_title('Daily Passenger Trend')
axes[0, 0].set_xlabel('Date')
axes[0, 0].set_ylabel('Total Passengers')
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].grid(True)


# 2. Hourly Passenger Trend

axes[0, 1].plot(
    hourly_avg.index,
    hourly_avg.values,
    marker='o'
)

axes[0, 1].set_title('Hourly Average Passenger Trend')
axes[0, 1].set_xlabel('Hour')
axes[0, 1].set_ylabel('Average Passengers')
axes[0, 1].grid(True)


# 3. Weekday vs Weekend

axes[1, 0].bar(
    day_comparison.index,
    day_comparison.values
)

axes[1, 0].set_title('Weekday vs Weekend Demand')
axes[1, 0].set_xlabel('Day Type')
axes[1, 0].set_ylabel('Average Passengers')
axes[1, 0].grid(axis='y')


# 4. Passenger Heatmap

sns.heatmap(
    heatmap_data,
    ax=axes[1, 1],
    cmap='YlOrRd',
    cbar_kws={'label': 'Passengers'}
)

axes[1, 1].set_title('Passenger Traffic Heatmap')
axes[1, 1].set_xlabel('Hour')
axes[1, 1].set_ylabel('Date')


# Display dashboard

plt.tight_layout(rect=[0, 0, 1, 0.96])

plt.show()


# Save Dashboard as PNG

plt.savefig(
    'TransitPulse_Dashboard.png',
    dpi=300,
    bbox_inches='tight'
)

print("Dashboard saved successfully!")

