-- 1. Monthly actual demand trend
SELECT
    strftime('%Y-%m', date) AS month,
    ROUND(AVG(daily_demand_mgd), 2) AS avg_demand_mgd,
    ROUND(AVG(temperature_f), 1) AS avg_temperature_f,
    ROUND(SUM(rainfall_in), 2) AS rainfall_in
FROM daily_history
GROUP BY strftime('%Y-%m', date)
ORDER BY month;


-- 2. Largest model forecast errors in the 90-day holdout
SELECT
    date,
    ROUND(actual_mgd, 2) AS actual_mgd,
    ROUND(model_forecast_mgd, 2) AS forecast_mgd,
    ROUND(model_error_mgd, 2) AS error_mgd,
    ROUND(model_abs_pct_error, 2) AS abs_pct_error
FROM test_predictions
ORDER BY model_abs_pct_error DESC
LIMIT 10;


-- 3. Average demand by weekday
SELECT
    CASE CAST(strftime('%w', date) AS INTEGER)
        WHEN 0 THEN 'Sunday'
        WHEN 1 THEN 'Monday'
        WHEN 2 THEN 'Tuesday'
        WHEN 3 THEN 'Wednesday'
        WHEN 4 THEN 'Thursday'
        WHEN 5 THEN 'Friday'
        WHEN 6 THEN 'Saturday'
    END AS weekday,
    ROUND(AVG(daily_demand_mgd), 2) AS avg_demand_mgd
FROM daily_history
GROUP BY CAST(strftime('%w', date) AS INTEGER)
ORDER BY CAST(strftime('%w', date) AS INTEGER);


-- 4. Weather sensitivity bands
SELECT
    CASE
        WHEN temperature_f < 50 THEN '<50 F'
        WHEN temperature_f < 70 THEN '50-69 F'
        WHEN temperature_f < 85 THEN '70-84 F'
        ELSE '85+ F'
    END AS temperature_band,
    COUNT(*) AS days,
    ROUND(AVG(daily_demand_mgd), 2) AS avg_demand_mgd
FROM daily_history
GROUP BY temperature_band
ORDER BY avg_demand_mgd;


-- 5. Highest forecast demand days in the next 30 days
SELECT
    date,
    ROUND(forecast_mgd, 2) AS forecast_mgd,
    ROUND(lower_80_mgd, 2) AS lower_80_mgd,
    ROUND(upper_80_mgd, 2) AS upper_80_mgd
FROM future_forecast
ORDER BY forecast_mgd DESC
LIMIT 10;


-- 6. Model comparison
SELECT
    model,
    ROUND(mae_mgd, 3) AS mae_mgd,
    ROUND(rmse_mgd, 3) AS rmse_mgd,
    ROUND(mape_pct, 2) AS mape_pct,
    ROUND(r2, 3) AS r2
FROM model_metrics
ORDER BY mape_pct;
