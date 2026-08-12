# Forecasting + Power BI Analysis

An end-to-end forecasting and business-intelligence portfolio project that predicts **daily utility demand**, evaluates the model against a seasonal baseline, produces a **30-day future forecast**, exports **Power BI-ready tables**, and includes reusable **DAX** and **SQL** analysis.

> **Portfolio note:** All data in this repository is synthetic. The workflow is realistic, but no employer, customer, or production data is included.

## Project Results

| Result | Value |
|---|---:|
| Historical days analyzed | 912 |
| Training rows | 794 |
| Holdout evaluation period | 90 days |
| Future forecast horizon | 30 days |
| Random Forest MAE | 1.22 MGD |
| Random Forest RMSE | 1.53 MGD |
| Random Forest MAPE | **2.81%** |
| Seasonal-naive baseline MAPE | 3.89% |
| MAPE improvement vs baseline | **27.8%** |
| Model R² | 0.661 |
| Unit tests | **4/4 passed** |

The model was evaluated on a chronological holdout from **2026-04-02 through 2026-06-30**. The future forecast covers **2026-07-01 through 2026-07-30**.

## Portfolio Visuals

### 90-Day Holdout: Actual vs Forecast

![Actual vs Forecast](assets/screenshots/01-forecast-vs-actual.png)

### 30-Day Future Forecast

![Future Forecast](assets/screenshots/02-future-forecast.png)

The shaded band is an approximate 80% empirical interval based on out-of-bag residual variation. It is useful for demonstration, but it is not a formally calibrated probabilistic interval.

### Feature Importance

![Feature Importance](assets/screenshots/03-feature-importance.png)

### Monthly Demand Trend

![Monthly Demand Trend](assets/screenshots/04-monthly-demand-trend.png)

> After building the Power BI report, add `assets/screenshots/05-powerbi-dashboard.png` as the final visual proof of the BI layer.

## Business Problem

Short-term demand forecasting can support:

- staffing
- resource planning
- budgeting
- energy planning
- capacity management
- maintenance scheduling

Historical averages alone can miss:

- weather effects
- weekly behavior
- annual seasonality
- recent demand changes
- holidays and weekends

This project creates a repeatable workflow that combines forecasting, model evaluation, SQL analysis, and Power BI reporting.

## Architecture

```mermaid
flowchart LR
    A[Synthetic Demand + Weather] --> B[Validation]
    B --> C[Feature Engineering]
    C --> D[Chronological Train/Test Split]
    D --> E[Random Forest]
    D --> F[Seasonal Naive Baseline]
    E --> G[Evaluation]
    F --> G
    G --> H[30-Day Forecast]
    G --> I[Power BI Tables]
    G --> J[SQLite Database]
    I --> K[Power BI Dashboard]
    J --> L[SQL Analysis]
```

## What This Project Demonstrates

- Python
- pandas
- NumPy
- scikit-learn
- time-series feature engineering
- chronological model evaluation
- baseline comparison
- recursive forecasting
- feature importance
- SQL / SQLite
- Power BI data modeling
- DAX measures
- business intelligence
- automated testing with pytest
- Git / GitHub portfolio structure

## Repository Structure

```text
forecasting-powerbi-analysis/
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_generation.py
│   ├── features.py
│   ├── modeling.py
│   ├── future.py
│   ├── outputs.py
│   └── pipeline.py
│
├── scripts/
│   ├── __init__.py
│   ├── generate_sample_data.py
│   └── run_pipeline.py
│
├── tests/
│   ├── test_features.py
│   └── test_metrics.py
│
├── data/
│   ├── input/
│   │   └── daily_demand.csv
│   └── output/
│       ├── test_predictions.csv
│       ├── future_forecast.csv
│       ├── model_metrics.csv
│       ├── feature_importance.csv
│       ├── monthly_summary.csv
│       └── forecasting_analysis.db
│
├── powerbi/
│   ├── README.md
│   ├── data_model.md
│   ├── measures.dax
│   └── data/
│       ├── fact_demand_forecast.csv
│       ├── dim_date.csv
│       ├── model_metrics.csv
│       ├── feature_importance.csv
│       └── monthly_summary.csv
│
├── sql/
│   ├── schema.sql
│   └── analysis_queries.sql
│
└── assets/
    └── screenshots/
        ├── 01-forecast-vs-actual.png
        ├── 02-future-forecast.png
        ├── 03-feature-importance.png
        └── 04-monthly-demand-trend.png
```

## Synthetic Dataset

The project generates fictional daily utility-demand data from 2024 through June 2026.

| Column | Meaning |
|---|---|
| `date` | Daily date |
| `temperature_f` | Synthetic daily temperature |
| `rainfall_in` | Synthetic rainfall |
| `is_weekend` | Weekend flag |
| `is_holiday` | Holiday flag |
| `daily_demand_mgd` | Fictional daily demand |

The target is influenced by:

- seasonality
- gradual trend
- temperature
- rainfall
- weekends
- holidays
- random operational variation

## Feature Engineering

### Weather features

- temperature
- rainfall

### Calendar features

- day of week
- month
- weekend flag
- holiday flag
- annual sine/cosine seasonality

### Time-series features

- `lag_1`
- `lag_7`
- trailing 7-day average
- trailing 28-day average

The rolling features use prior observations only.

For example:

```python
rolling_7 = target.shift(1).rolling(7).mean()
```

The `shift(1)` is important because it prevents today's actual demand from leaking into today's prediction features.

## Forecast Model

The primary model is:

```text
RandomForestRegressor
```

Why it works well for this portfolio project:

- captures nonlinear relationships
- handles interaction between weather and seasonal features
- works with lag and rolling predictors
- provides feature importance
- gives a strong comparison against a simple baseline

## Time-Aware Evaluation

For forecasting, random train/test splitting can leak future patterns into training.

This project uses a chronological split:

```text
Earlier observations
        ↓
Training data

Most recent 90 days
        ↓
Holdout test period
```

The holdout is:

```text
2026-04-02 → 2026-06-30
```

## Baseline Forecast

The comparison baseline is:

```text
Seasonal Naive Forecast = demand from 7 days earlier
```

This is intentionally simple and explainable.

The key question is:

> Does machine learning outperform simply using last week's value?

### Result

```text
Random Forest MAPE:      2.81%
Seasonal Naive MAPE:     3.89%
MAPE improvement:        27.8%
```

## Evaluation Metrics

### MAE

Mean Absolute Error measures average absolute forecast error.

```text
MAE = 1.22 MGD
```

### RMSE

RMSE penalizes larger forecast misses more heavily.

```text
RMSE = 1.53 MGD
```

### MAPE

Mean Absolute Percentage Error expresses forecast error as a percentage.

```text
MAPE = 2.81%
```

### R²

R² measures the proportion of holdout variation explained by the model.

```text
R² = 0.661
```

## 30-Day Future Forecast

After holdout evaluation, the model creates a recursive 30-day forecast.

Future weather is unknown in this offline demo, so the project uses historical calendar-day weather normals for the future exogenous inputs.

In a production system these could be replaced with:

- weather forecast API
- planned operating schedules
- outage schedules
- special-event calendars
- economic or customer-demand drivers

## Power BI Integration

The Python pipeline automatically creates:

```text
powerbi/data/
├── fact_demand_forecast.csv
├── dim_date.csv
├── model_metrics.csv
├── feature_importance.csv
└── monthly_summary.csv
```

### Power BI relationship

```text
dim_date[date]  1 ─────── *  fact_demand_forecast[date]
```

Detailed instructions:

```text
powerbi/README.md
```

Data-model documentation:

```text
powerbi/data_model.md
```

Ready-to-use DAX:

```text
powerbi/measures.dax
```

## Included DAX Measures

The DAX file includes measures for:

- Actual Demand
- Forecast Demand
- Forecast Variance
- Forecast Variance %
- MAPE
- Forecast Accuracy %
- Average Actual Demand
- Average Forecast Demand
- Peak Future Forecast
- Future Forecast Days

## Recommended Power BI Dashboard

### KPI cards

- Forecast Accuracy %
- MAPE %
- Average Actual Demand
- Peak Future Forecast

### Actual vs Forecast

Line chart:

```text
Axis: dim_date[date]

Values:
Actual Demand MGD
Forecast Demand MGD
```

### Future Forecast

Display:

- model forecast
- lower 80% interval
- upper 80% interval

Filter:

```text
record_type = Future
```

### Feature Importance

Horizontal bar chart:

```text
Axis: feature
Value: importance
```

### Weather Relationship

Scatter:

```text
X = temperature_f
Y = daily_demand_mgd
```

### Forecast Error Table

Display:

- date
- actual demand
- forecast demand
- variance

## SQL Analysis

The pipeline creates a SQLite database:

```text
data/output/forecasting_analysis.db
```

Tables:

```text
daily_history
test_predictions
future_forecast
model_metrics
feature_importance
```

Ready-made SQL is provided in:

```text
sql/analysis_queries.sql
```

Queries include:

- monthly demand trends
- largest forecast misses
- weekday demand behavior
- temperature-band analysis
- highest forecast days
- model comparison

## Quick Start

### 1. Open the project

```powershell
cd forecasting-powerbi-analysis
code .
```

### 2. Create the virtual environment

```powershell
python -m venv .venv
```

### 3. Activate it

```powershell
.\.venv\Scripts\Activate.ps1
```

You should see:

```text
(.venv) PS ...\forecasting-powerbi-analysis>
```

### 4. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 5. Verify the interpreter

```powershell
python -c "import sys; print(sys.executable)"
```

It should point to:

```text
forecasting-powerbi-analysis\.venv\Scripts\python.exe
```

### 6. Run tests

```powershell
python -m pytest -q
```

Current tested result:

```text
4 passed
```

### 7. Regenerate the synthetic source data

```powershell
python -m scripts.generate_sample_data
```

Expected:

```text
Rows: 912
Date range: 2024-01-01 to 2026-06-30
```

### 8. Run the complete pipeline

```powershell
python -m scripts.run_pipeline
```

Current result:

```text
Historical days: 912
Training rows: 794
Holdout days: 90
Future forecast days: 30
Model MAPE: 2.81%
Baseline MAPE: 3.89%
MAPE improvement vs baseline: 27.8%
Model R²: 0.661
```

## Output Files

The pipeline generates:

```text
data/output/
├── test_predictions.csv
├── future_forecast.csv
├── model_metrics.csv
├── feature_importance.csv
├── monthly_summary.csv
├── run_summary.json
└── forecasting_analysis.db
```

## Testing

Four unit tests currently verify:

1. lag features use prior values correctly
2. invalid rainfall is rejected
3. perfect forecast metrics return zero error
4. imperfect predictions produce positive error metrics

Current result:

```text
4/4 tests passed
```

## Engineering Decisions

### Synthetic data only

The public project contains no sensitive operational information.

### Chronological split

Forecast evaluation respects time order.

### Baseline comparison

The ML model must beat a simple business-relevant alternative.

### Leakage-aware feature engineering

Current target values are not used to create current forecast predictors.

### Reproducibility

The synthetic data generator uses a fixed random seed.

### BI-ready architecture

Python outputs are structured for direct use in Power BI rather than ending only in charts.

### SQL layer

The same results are queryable through SQLite and reusable SQL.

## Skills Demonstrated

`Python` · `pandas` · `NumPy` · `scikit-learn` · `Forecasting` · `Time Series` · `Feature Engineering` · `Model Evaluation` · `Power BI` · `DAX` · `SQL` · `SQLite` · `Business Intelligence` · `Data Visualization` · `pytest` · `Git`

## Resume-Ready Bullet

> Built an end-to-end demand forecasting and BI pipeline using Python, pandas, scikit-learn, SQL, and Power BI-ready data models; engineered weather, calendar, lag, and rolling features, evaluated a Random Forest on a chronological 90-day holdout, improved MAPE by **27.8%** versus a seasonal-naive baseline, and generated a 30-day operational forecast with automated reporting outputs.

## GitHub Setup

### Repository name

```text
forecasting-powerbi-analysis
```

### Description

```text
End-to-end demand forecasting project using Python, scikit-learn, SQL, and Power BI-ready analytics with time-aware evaluation and a 30-day forecast.
```

### Topics

```text
python
time-series
forecasting
machine-learning
scikit-learn
power-bi
dax
sql
pandas
data-analytics
business-intelligence
predictive-analytics
```

## Future Improvements

- build the Power BI dashboard and add its screenshot
- connect a live weather API
- add walk-forward cross-validation
- compare Random Forest with gradient boosting
- calibrate prediction intervals
- schedule automatic refreshes
- deploy with Azure Functions
- store outputs in Azure SQL or Microsoft Fabric
- add model monitoring and drift detection

## License

MIT License.
