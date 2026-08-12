from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    FEATURE_COLUMNS,
    FUTURE_DAYS,
    INPUT_FILE,
    OUTPUT_DIR,
    POWERBI_DATA_DIR,
    RANDOM_STATE,
    SCREENSHOT_DIR,
    TARGET_COLUMN,
    TEST_DAYS,
)
from src.features import create_features, validate_source_data
from src.future import (
    build_future_weather_normals,
    recursive_future_forecast,
)
from src.modeling import (
    calculate_oob_residual_std,
    evaluate_forecast,
    feature_importance_table,
    train_random_forest,
)
from src.outputs import (
    build_date_dimension,
    build_monthly_summary,
    build_powerbi_fact,
    create_charts,
    write_sqlite_database,
)


def run_pipeline(
    input_file: Path = INPUT_FILE,
    output_dir: Path = OUTPUT_DIR,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    POWERBI_DATA_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading daily demand data...")
    history = pd.read_csv(input_file, parse_dates=["date"])
    validate_source_data(history)
    print(f"Loaded {len(history)} historical days.")

    print("Creating forecasting features...")
    featured = create_features(history)
    model_df = featured.dropna(
        subset=FEATURE_COLUMNS + [TARGET_COLUMN]
    ).copy()

    if len(model_df) <= TEST_DAYS:
        raise ValueError(
            "Not enough rows for the configured holdout period."
        )

    train = model_df.iloc[:-TEST_DAYS].copy()
    test = model_df.iloc[-TEST_DAYS:].copy()

    print(
        f"Training Random Forest on {len(train)} rows; "
        f"holding out {len(test)} days..."
    )
    model = train_random_forest(
        train,
        FEATURE_COLUMNS,
        TARGET_COLUMN,
        RANDOM_STATE,
    )

    model_pred = model.predict(test[FEATURE_COLUMNS])
    baseline_pred = test["lag_7"].to_numpy()

    model_metrics = evaluate_forecast(
        test[TARGET_COLUMN],
        model_pred,
    )
    baseline_metrics = evaluate_forecast(
        test[TARGET_COLUMN],
        baseline_pred,
    )

    improvement_pct = (
        (
            baseline_metrics.mape_pct
            - model_metrics.mape_pct
        )
        / baseline_metrics.mape_pct
        * 100
    )

    test_predictions = pd.DataFrame(
        {
            "date": test["date"].to_numpy(),
            "actual_mgd": test[TARGET_COLUMN].to_numpy(),
            "model_forecast_mgd": model_pred,
            "baseline_forecast_mgd": baseline_pred,
        }
    )
    test_predictions["model_error_mgd"] = (
        test_predictions["actual_mgd"]
        - test_predictions["model_forecast_mgd"]
    )
    test_predictions["model_abs_pct_error"] = (
        np.abs(test_predictions["model_error_mgd"])
        / test_predictions["actual_mgd"]
        * 100
    )

    metrics_df = pd.DataFrame(
        [
            {
                "model": "Random Forest",
                "mae_mgd": model_metrics.mae,
                "rmse_mgd": model_metrics.rmse,
                "mape_pct": model_metrics.mape_pct,
                "r2": model_metrics.r2,
            },
            {
                "model": "Seasonal Naive (Lag 7)",
                "mae_mgd": baseline_metrics.mae,
                "rmse_mgd": baseline_metrics.rmse,
                "mape_pct": baseline_metrics.mape_pct,
                "r2": baseline_metrics.r2,
            },
        ]
    )

    residual_std = calculate_oob_residual_std(
        model,
        train[TARGET_COLUMN],
    )

    print("Creating 30-day recursive future forecast...")
    future_dates = pd.date_range(
        history["date"].max() + pd.Timedelta(days=1),
        periods=FUTURE_DAYS,
        freq="D",
    )
    future_exogenous = build_future_weather_normals(
        history,
        future_dates,
    )
    future_forecast = recursive_future_forecast(
        model=model,
        history=history,
        future_exogenous=future_exogenous,
        feature_columns=FEATURE_COLUMNS,
        target_column=TARGET_COLUMN,
        residual_std=residual_std,
    )

    importance = feature_importance_table(
        model,
        FEATURE_COLUMNS,
    )
    monthly_summary = build_monthly_summary(
        history,
        test_predictions,
    )

    powerbi_fact = build_powerbi_fact(
        history,
        test_predictions,
        future_forecast,
    )
    date_dim = build_date_dimension(
        powerbi_fact["date"].min(),
        powerbi_fact["date"].max(),
    )

    print("Writing forecasting outputs...")
    test_predictions.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )
    future_forecast.to_csv(
        output_dir / "future_forecast.csv",
        index=False,
    )
    metrics_df.to_csv(
        output_dir / "model_metrics.csv",
        index=False,
    )
    importance.to_csv(
        output_dir / "feature_importance.csv",
        index=False,
    )
    monthly_summary.to_csv(
        output_dir / "monthly_summary.csv",
        index=False,
    )

    print("Writing Power BI-ready tables...")
    powerbi_fact.to_csv(
        POWERBI_DATA_DIR / "fact_demand_forecast.csv",
        index=False,
    )
    date_dim.to_csv(
        POWERBI_DATA_DIR / "dim_date.csv",
        index=False,
    )
    metrics_df.to_csv(
        POWERBI_DATA_DIR / "model_metrics.csv",
        index=False,
    )
    importance.to_csv(
        POWERBI_DATA_DIR / "feature_importance.csv",
        index=False,
    )
    monthly_summary.to_csv(
        POWERBI_DATA_DIR / "monthly_summary.csv",
        index=False,
    )

    print("Building SQLite analysis database...")
    write_sqlite_database(
        output_dir / "forecasting_analysis.db",
        history,
        test_predictions,
        future_forecast,
        metrics_df,
        importance,
    )

    print("Creating portfolio charts...")
    create_charts(
        test_predictions,
        future_forecast,
        importance,
        monthly_summary,
        SCREENSHOT_DIR,
    )

    result = {
        "historical_days": int(len(history)),
        "training_rows": int(len(train)),
        "test_days": int(len(test)),
        "future_days": int(len(future_forecast)),
        "model_mae_mgd": model_metrics.mae,
        "model_rmse_mgd": model_metrics.rmse,
        "model_mape_pct": model_metrics.mape_pct,
        "model_r2": model_metrics.r2,
        "baseline_mape_pct": baseline_metrics.mape_pct,
        "mape_improvement_pct": float(improvement_pct),
        "test_start": str(test["date"].min().date()),
        "test_end": str(test["date"].max().date()),
        "forecast_start": str(
            future_forecast["date"].min().date()
        ),
        "forecast_end": str(
            future_forecast["date"].max().date()
        ),
    }

    (output_dir / "run_summary.json").write_text(
        __import__("json").dumps(result, indent=2),
        encoding="utf-8",
    )

    print("Pipeline completed successfully.")
    return result
