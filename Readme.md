# TransitPulse 🚆
### Public Transport Passenger Analytics System

## About the Project
TransitPulse is a Python-based public transport passenger analytics project designed to analyze passenger boarding patterns, identify peak hours, and understand crowd demand trends using data analytics and visualization.

## Problem Statement
Understanding passenger demand is important for public transport planning. TransitPulse analyzes historical passenger boarding data to identify busy hours, high-demand days, and unusual passenger traffic patterns.

## Objectives
- Analyze public transport passenger data.
- Identify peak passenger hours.
- Compare weekday and weekend demand.
- Detect potential outliers using the IQR method.
- Visualize passenger traffic patterns.
- Generate meaningful data-driven insights.

## Technology Stack
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- plotly
- scikit-learn 
- joblib

## Dataset Description
Dataset: CMRL Hourly Ridership

Columns:
- date
- hour
- boardings
- is_partial

Cleaned Dataset:
- Total Records: 449
- Date Range: 17 August 2026 – 5 September 2026
- Missing Values: None
- Duplicate Records: None

## Key Features
1. Data Exploration
2. Data Cleaning and Preprocessing
3. Daily Passenger Analysis
4. Hourly Passenger Analysis
5. Weekday vs Weekend Comparison
6. Rush Hour Analysis
7. Crowd Level Classification
8. Outlier Detection using IQR
9. Data Visualization
10. Passenger Traffic Heatmap
11. Analytics Dashboard

## Key Findings
- Peak Hour: 7 AM
- Highest Demand Day: Thursday
- Highest Demand Period: Evening
- Total Identified Outliers: 11
- Weekday Average Boardings: 16,764.73
- Weekend Average Boardings: 12,193.27

## Future Scope
- Machine Learning-based passenger crowd prediction.
- Real-time passenger demand monitoring.
- Advanced analytics dashboard.
- Better public transport planning through predictive insights.

## Author
Charitra Yogi
.\.venv\Scripts\python.exe -m streamlit run TransitPulse/app.py

## Project Status
Python-based data analytics phase in development. Machine Learning integration planned.