# Sales Forecasting System

> End-to-end production-ready time series forecasting for weekly beverage sales
> across 43 US states — powered by ARIMA, Prophet, XGBoost, and LSTM with
> automatic model selection and a REST API.

---

## What It Does

- Trains **4 forecasting models** on historical weekly sales data
- **Auto-selects the best model** based on RMSE on a held-out validation set
- Forecasts the **next 8 weeks of sales** for any US state
- Serves predictions via a **REST API** (FastAPI)
- Includes a **visual dashboard** (Streamlit) with a clickable US map

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run demo for one state
python run_demo.py --state California --skip-lstm

# 3. Start the REST API
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 4. Start the dashboard (new terminal)
streamlit run streamlit_app.py
```

- API docs  : http://localhost:8000/docs
- Dashboard : http://localhost:8501

---

## Dataset

| Field      | Detail                          |
|------------|---------------------------------|
| Source     | Forecasting_Case_Study.xlsx     |
| States     | 43 US states                    |
| Category   | Beverages                       |
| Date range | Jan 2019 - Dec 2023             |
| Frequency  | Weekly (resampled to W-MON)     |
| Rows       | 256 weeks per state             |

---

## Project Structure

```
forecasting_system/
|
|-- data/
|   `-- sales_data.xlsx
|
|-- src/
|   |-- data_processor.py        # Load, clean, resample to weekly
|   |-- feature_engineering.py   # Lag, rolling, calendar, holiday features
|   |-- forecaster.py            # Pipeline orchestrator + model selector
|   `-- models/
|       |-- arima_model.py       # ARIMA with fast AIC order search
|       |-- prophet_model.py     # Facebook Prophet
|       |-- xgboost_model.py     # XGBoost with recursive forecasting
|       `-- lstm_model.py        # 2-layer LSTM deep learning model
|
|-- api/
|   `-- main.py                  # FastAPI REST API
|
|-- artifacts/                   # Saved forecast JSON files
|-- streamlit_app.py             # Interactive dashboard
|-- run_demo.py                  # Command-line demo
|-- requirements.txt
`-- README.md
```

---

## Models

### ARIMA
- Auto-selects best order from 9 proven candidates using AIC
- Fast search completes in under 60 seconds
- Handles trend and differencing automatically

### Prophet
- Facebook / Meta Prophet library
- Yearly and weekly seasonality enabled
- Automatic changepoint detection for trend shifts

### XGBoost
- Gradient boosted trees with 300 estimators
- Trained on 15 engineered features (lags, rolling stats, calendar)
- Recursive multi-step forecasting

### LSTM
- 2-layer LSTM neural network (64 to 32 units)
- 12-week lookback window
- Min-max scaled per state, early stopping enabled
- Skip with --skip-lstm flag for faster runs

---

## Feature Engineering

| Feature              | Description                                      |
|----------------------|--------------------------------------------------|
| lag_1d               | Sales 1 week ago                                 |
| lag_7d               | Sales 1 week ago (7-day equivalent)              |
| lag_30d              | Sales 4 weeks ago (30-day equivalent)            |
| roll_mean_4w/8w/12w  | Rolling mean over 4, 8, 12 weeks                |
| roll_std_4w/8w/12w   | Rolling std dev over 4, 8, 12 weeks             |
| week_of_year         | ISO week number (1-53)                           |
| month                | Month (1-12)                                     |
| quarter              | Quarter (1-4)                                    |
| day_of_week          | Weekday (0=Mon, 6=Sun)                           |
| year                 | Calendar year                                    |
| holiday_flag         | 1 if within 3 days of a US federal holiday       |

All rolling and lag features use shift(1) to prevent data leakage.
Train / validation split is strictly temporal -- last 8 weeks held out.

---

## How Model Selection Works

```
Full series
    |
    |-- Train (all weeks except last 8)
    `-- Validation (last 8 weeks)
         |
         +--> Fit ARIMA   --> RMSE on validation
         +--> Fit Prophet --> RMSE on validation
         +--> Fit XGBoost --> RMSE on validation
         +--> Fit LSTM    --> RMSE on validation
         |
         Select model with lowest RMSE
         |
         Re-fit winner on full series
         |
         Forecast next 8 weeks
```

---

## REST API Endpoints

| Method | Endpoint                  | Description                  |
|--------|---------------------------|------------------------------|
| GET    | /                         | Health check                 |
| GET    | /states                   | List all 43 states           |
| POST   | /forecast/{state}         | Forecast one state           |
| POST   | /forecast/batch           | Forecast multiple states     |
| GET    | /forecast/cached/{state}  | Return cached result         |
| DELETE | /cache                    | Clear all cached forecasts   |

### Example Request

```bash
curl -X POST "http://localhost:8000/forecast/Texas?skip_lstm=true"
```

### Example Response

```json
{
  "state": "Texas",
  "best_model": "Prophet",
  "horizon_weeks": 8,
  "metrics": {
    "ARIMA":   { "rmse": 121578920, "mae": 115108433, "mape": 31.63 },
    "Prophet": { "rmse":  85558958, "mae":  77117193, "mape": 21.09 },
    "XGBoost": { "rmse":  89375060, "mae":  80523850, "mape": 21.87 }
  },
  "forecast": [
    { "date": "2023-12-11", "predicted_sales": 282533931.32 },
    { "date": "2023-12-18", "predicted_sales": 277978924.82 },
    { "date": "2023-12-25", "predicted_sales": 265562181.34 },
    { "date": "2024-01-01", "predicted_sales": 248067727.82 },
    { "date": "2024-01-08", "predicted_sales": 238648917.83 },
    { "date": "2024-01-15", "predicted_sales": 244242335.61 },
    { "date": "2024-01-22", "predicted_sales": 256439614.51 },
    { "date": "2024-01-29", "predicted_sales": 261459051.04 }
  ],
  "computed_at": "2026-05-07T16:00:00"
}
```

---

## Dashboard

The Streamlit dashboard connects to the FastAPI backend and provides:

- Clickable US map to select any state visually
- Dropdown selector synced with the map
- Forecast weeks slider (4 to 16 weeks)
- Skip LSTM toggle for faster runs
- Line chart of the 8-week forecast with area fill
- Model comparison cards showing RMSE and MAPE for each model
- Forecast table with exact dollar values per week
- Raw JSON response viewer

---

## Demo Script

```bash
# Default -- California, 8 weeks, skip LSTM
python run_demo.py --state California --skip-lstm

# Custom state and horizon
python run_demo.py --state Texas --horizon 12

# Include all 4 models including LSTM
python run_demo.py --state Florida
```

Sample output:

```
============================================================
  Forecasting System  |  State: California
============================================================

Series    : 256 weekly observations
Date range: 2019-01-14 to 2023-12-04

--------------------------------------------------------------
Model Comparison (validation set):
--------------------------------------------------------------
  Model            RMSE               MAE       MAPE
--------------------------------------------------------------
  ARIMA      22,425,986         21,949,879      2.50%  <-- BEST
  Prophet    56,233,380         53,293,904      6.06%
  XGBoost    45,163,305         40,224,441      4.57%
--------------------------------------------------------------

8-Week Forecast -- California:
--------------------------------------------
  Date              Predicted Sales
--------------------------------------------
  2023-12-11        $877,797,765.03
  2023-12-18        $876,669,190.86
  2023-12-25        $876,669,190.86
  2024-01-01        $876,669,190.86
  2024-01-08        $876,669,190.86
  2024-01-15        $876,669,190.86
  2024-01-22        $876,669,190.86
  2024-01-29        $876,669,190.86
--------------------------------------------

Result saved to : artifacts/California_forecast.json
Done.
```

---

## Requirements

```
pandas >= 2.0
numpy >= 1.24
openpyxl >= 3.1
statsmodels >= 0.14
prophet >= 1.1
xgboost >= 2.0
tensorflow >= 2.13
scikit-learn >= 1.3
holidays >= 0.37
fastapi >= 0.110
uvicorn >= 0.27
pydantic >= 2.0
streamlit >= 1.30
plotly >= 5.0
```

---

## Assignment Coverage

| Requirement                        | Implementation                                            |
|------------------------------------|-----------------------------------------------------------|
| Handle missing dates               | Resample to W-MON + linear interpolation + ffill/bfill    |
| Handle missing values              | Interpolation inside data_processor.py                    |
| Handle seasonality and trend       | SARIMA seasonal terms + Prophet yearly/weekly seasonality |
| Auto model selection               | Lowest RMSE on 8-week hold-out, re-fit on full data       |
| Serve via API                      | FastAPI with 5 endpoints + Swagger UI at /docs            |
| ARIMA / SARIMA                     | arima_model.py with AIC grid search                       |
| Facebook Prophet                   | prophet_model.py with yearly + weekly seasonality         |
| XGBoost with lag features          | xgboost_model.py with 15 features + recursive forecast    |
| LSTM                               | lstm_model.py with 2-layer network + early stopping       |
| Lag features t-1, t-7, t-30        | lag_1d, lag_7d, lag_30d in feature_engineering.py         |
| Rolling mean and std               | roll_mean and roll_std over 4, 8, 12 weeks                |
| Day of week, month, holiday flag   | week_of_year, month, quarter, day_of_week, holiday_flag   |
| No leakage in train/val split      | shift(1) before rolling + strict temporal split           |
