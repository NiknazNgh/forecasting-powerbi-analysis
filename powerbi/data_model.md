# Power BI Data Model

## Tables

### `fact_demand_forecast.csv`

Primary fact table.

Important fields:

- `date`
- `daily_demand_mgd`
- `model_forecast_mgd`
- `baseline_forecast_mgd`
- `lower_80_mgd`
- `upper_80_mgd`
- `temperature_f`
- `rainfall_in`
- `record_type`

`record_type` identifies:

- `Historical`
- `Test`
- `Future`

### `dim_date.csv`

Date dimension containing:

- year
- quarter
- month
- year-month
- day of week
- weekend flag

### `model_metrics.csv`

Model-level evaluation metrics.

### `feature_importance.csv`

Random Forest feature importance.

### `monthly_summary.csv`

Monthly actual demand, weather, and holdout forecast summaries.

## Relationship

Create this relationship:

```text
dim_date[date]  1 ─────── *  fact_demand_forecast[date]
```

Use a single-direction relationship from `dim_date` to the fact table.

Mark `dim_date` as the Power BI Date Table using the `date` column.
