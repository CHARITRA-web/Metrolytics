
# Metrolytics 🚇
### AI/ML-Powered Metro Passenger Demand Analysis & Forecasting

Metrolytics is an AI/ML-based passenger demand analysis and forecasting platform developed to analyze Chennai Metro ridership patterns. It uses historical passenger data to identify travel trends, understand peak-hour demand, analyze crowd levels, and predict passenger demand using Machine Learning.

The project combines data analysis, visualization, and predictive modeling into an interactive Streamlit dashboard to support better understanding of urban public transportation demand.

## 🎯 Project Objectives

- Analyze hourly and daily Chennai Metro passenger demand.
- Identify peak travel hours and passenger traffic patterns.
- Compare weekday and weekend ridership.
- Understand passenger demand distribution and variations.
- Predict hourly passenger demand using Machine Learning.
- Present analytical insights through an interactive dashboard.

## ✨ Key Features

- **Data Analysis:** Explore passenger ridership patterns and trends.
- **Data Preprocessing:** Clean and validate the dataset before analysis.
- **Peak Hour Identification:** Identify periods of high passenger demand.
- **Demand Forecasting:** Predict passenger demand using a trained ML model.
- **Data Visualization:** Interactive charts and graphical representations.
- **Dashboard:** Streamlit-based interface for exploring analytical insights.
- **Model Evaluation:** Evaluate prediction performance using regression metrics.
## 🖥️ Dashboard Preview

### Main Dashboard

The Metrolytics dashboard provides an interactive overview of Chennai Metro passenger demand, including daily traffic trends, weekday and weekend comparisons, and passenger distribution across different time slots.

![Metrolytics Dashboard Overview](screenshots/dashboard-overview.webp)

### Passenger Demand Prediction

The prediction module uses a trained Random Forest Regressor to forecast hourly passenger demand and identify expected peak travel hours.

![Metrolytics Prediction Dashboard](screenshots/dashboard-prediction.webp)

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Random Forest Regressor | Passenger demand prediction |
| Joblib | Model serialization |
| Streamlit | Interactive dashboard |

## 📊 Dataset Information

The project uses historical Chennai Metro passenger ridership data.

**Dataset Details:**
- Raw dataset records: 459
- Processed records: 449
- Time period: 17 August 2026 – 5 September 2026
- Target variable: `boardings`
- Time-based attribute: `hour`

**Data Preprocessing:**
- Converted date values into datetime format.
- Removed partial records for consistent analysis.
- Validated required columns and numerical values.
- Checked missing values, duplicate records, and invalid entries.

## 🤖 Machine Learning Model

Metrolytics uses a **Random Forest Regressor** to forecast passenger demand.

### Feature Engineering

Seven features were created:

1. Hour
2. Day
3. Day of Week
4. Month
5. Is Weekend
6. Hour Sin
7. Hour Cos

The cyclical hour features help the model understand the continuous nature of time.

### Model Configuration

| Parameter | Value |
|---|---|
| Model | Random Forest Regressor |
| Number of Estimators | 200 |
| Random State | 42 |
| Criterion | Squared Error |
| Minimum Samples Leaf | 2 |
| Parallel Processing | All Available Cores |
| Train-Test Split | 80:20 |
| Split Strategy | Chronological |

## 📈 Model Evaluation

The model was evaluated using regression performance metrics.

| Evaluation Metric | Result |
|---|---:|
| MAE | 3791.53 |
| RMSE | 5290.91 |
| R² Score | 0.7922 |

**R² Score:** The model explains approximately 79.22% of the variation in the test dataset.

**MAE:** Measures the average absolute difference between actual and predicted passenger counts.

**RMSE:** Measures prediction errors while giving greater weight to larger errors.

## 📁 Project Structure

```text
Metrolytics/
│
├── analysis/
│   ├── data_analysis.py
│   ├── data_cleaning.py
│   ├── data_quality.py
│   └── data_validation.py
│
├── dataset/
│   ├── cmrl_hourly_ridership.csv
│   ├── cmrl_station_summary.csv
│   └── cmrl_stationflow_daily.csv
│
├── ml/
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── predict.py
│   └── passenger_model.pkl
│
├── visualization/
│   └── charts.py
│
├── app2.py
├── main.py
├── requirements.txt
├── Readme.md
└── .gitignore
```

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/CHARITRA-web/Metrolytics.git
```

**2. Navigate to the project directory**

```bash
cd Metrolytics
```

**3. Install the required dependencies**

```bash
python -m pip install -r requirements.txt
```

**4. Run the Streamlit dashboard**

```bash
python -m streamlit run app2.py
```

The dashboard will open in your web browser through a local Streamlit server.

## 🔮 Future Scope

- Integration of real-time passenger ridership data.
- Advanced time-series forecasting techniques.
- Integration of weather, holidays, and special event data.
- Station-wise passenger demand forecasting.
- Improved prediction accuracy through model optimization.
- Deployment on a cloud platform for wider accessibility.

## 👨‍💻 Developer

**Charitra Yogi**

GitHub: [CHARITRA-web](https://github.com/CHARITRA-web)

---

**Metrolytics – Turning Metro Ridership Data into Meaningful Insights.**


.\.venv\Scripts\python.exe -m streamlit run TransitPulse/app.py

