from __future__ import annotations

import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build_monthly_summary(
    history: pd.DataFrame,
    test_predictions: pd.DataFrame,
) -> pd.DataFrame:
    hist = history.copy()
    hist["date"] = pd.to_datetime(hist["date"])
    hist["month"] = hist["date"].dt.to_period("M").astype(str)

    actual_monthly = (
        hist.groupby("month", as_index=False)
        .agg(
            avg_actual_demand_mgd=("daily_demand_mgd", "mean"),
            total_actual_demand_mgd=("daily_demand_mgd", "sum"),
            avg_temperature_f=("temperature_f", "mean"),
            total_rainfall_in=("rainfall_in", "sum"),
        )
    )

    pred = test_predictions.copy()
    pred["date"] = pd.to_datetime(pred["date"])
    pred["month"] = pred["date"].dt.to_period("M").astype(str)

    forecast_monthly = (
        pred.groupby("month", as_index=False)
        .agg(
            avg_model_forecast_mgd=("model_forecast_mgd", "mean"),
            avg_baseline_forecast_mgd=(
                "baseline_forecast_mgd",
                "mean",
            ),
            test_days=("date", "count"),
        )
    )

    return actual_monthly.merge(
        forecast_monthly,
        on="month",
        how="left",
    )


def build_date_dimension(
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "year": dates.year,
            "quarter": "Q" + dates.quarter.astype(str),
            "month_number": dates.month,
            "month_name": dates.month_name(),
            "year_month": dates.to_period("M").astype(str),
            "day_of_week_number": dates.dayofweek + 1,
            "day_of_week": dates.day_name(),
            "is_weekend": (dates.dayofweek >= 5).astype(int),
        }
    )


def build_powerbi_fact(
    history: pd.DataFrame,
    test_predictions: pd.DataFrame,
    future_forecast: pd.DataFrame,
) -> pd.DataFrame:
    hist = history[
        [
            "date",
            "daily_demand_mgd",
            "temperature_f",
            "rainfall_in",
            "is_weekend",
            "is_holiday",
        ]
    ].copy()
    hist["date"] = pd.to_datetime(hist["date"])
    hist["record_type"] = "Historical"
    hist["model_forecast_mgd"] = np.nan
    hist["baseline_forecast_mgd"] = np.nan
    hist["lower_80_mgd"] = np.nan
    hist["upper_80_mgd"] = np.nan

    pred = test_predictions.copy()
    pred["date"] = pd.to_datetime(pred["date"])

    forecast_map = pred.set_index("date")[
        ["model_forecast_mgd", "baseline_forecast_mgd"]
    ]

    hist = hist.set_index("date")
    common = hist.index.intersection(forecast_map.index)
    hist.loc[common, "model_forecast_mgd"] = forecast_map.loc[
        common, "model_forecast_mgd"
    ]
    hist.loc[common, "baseline_forecast_mgd"] = forecast_map.loc[
        common, "baseline_forecast_mgd"
    ]
    hist.loc[common, "record_type"] = "Test"

    hist = hist.reset_index()

    fut = future_forecast.copy()
    fut["date"] = pd.to_datetime(fut["date"])
    future_rows = pd.DataFrame(
        {
            "date": fut["date"],
            "daily_demand_mgd": np.nan,
            "temperature_f": fut["temperature_normal_f"],
            "rainfall_in": fut["rainfall_normal_in"],
            "is_weekend": (
                fut["date"].dt.dayofweek >= 5
            ).astype(int),
            "is_holiday": (
                (
                    (fut["date"].dt.month == 7)
                    & (fut["date"].dt.day == 4)
                )
            ).astype(int),
            "record_type": "Future",
            "model_forecast_mgd": fut["forecast_mgd"],
            "baseline_forecast_mgd": np.nan,
            "lower_80_mgd": fut["lower_80_mgd"],
            "upper_80_mgd": fut["upper_80_mgd"],
        }
    )

    fact = pd.concat([hist, future_rows], ignore_index=True)
    return fact.sort_values("date").reset_index(drop=True)


def write_sqlite_database(
    db_path: Path,
    history: pd.DataFrame,
    test_predictions: pd.DataFrame,
    future_forecast: pd.DataFrame,
    metrics: pd.DataFrame,
    feature_importance: pd.DataFrame,
) -> None:
    if db_path.exists():
        db_path.unlink()

    with sqlite3.connect(db_path) as conn:
        history.to_sql(
            "daily_history",
            conn,
            index=False,
            if_exists="replace",
        )
        test_predictions.to_sql(
            "test_predictions",
            conn,
            index=False,
            if_exists="replace",
        )
        future_forecast.to_sql(
            "future_forecast",
            conn,
            index=False,
            if_exists="replace",
        )
        metrics.to_sql(
            "model_metrics",
            conn,
            index=False,
            if_exists="replace",
        )
        feature_importance.to_sql(
            "feature_importance",
            conn,
            index=False,
            if_exists="replace",
        )


def create_charts(
    test_predictions: pd.DataFrame,
    future_forecast: pd.DataFrame,
    feature_importance: pd.DataFrame,
    monthly_summary: pd.DataFrame,
    screenshot_dir: Path,
) -> None:
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    pred = test_predictions.copy()
    pred["date"] = pd.to_datetime(pred["date"])

    fig = plt.figure(figsize=(12, 6))
    plt.plot(pred["date"], pred["actual_mgd"], label="Actual")
    plt.plot(
        pred["date"],
        pred["model_forecast_mgd"],
        label="Model Forecast",
    )
    plt.title("90-Day Holdout: Actual vs Model Forecast")
    plt.xlabel("Date")
    plt.ylabel("Daily Demand (MGD)")
    plt.legend()
    plt.tight_layout()
    fig.savefig(
        screenshot_dir / "01-forecast-vs-actual.png",
        dpi=160,
    )
    plt.close(fig)

    fut = future_forecast.copy()
    fut["date"] = pd.to_datetime(fut["date"])

    fig = plt.figure(figsize=(12, 6))
    plt.plot(
        fut["date"],
        fut["forecast_mgd"],
        label="30-Day Forecast",
    )
    plt.fill_between(
        fut["date"],
        fut["lower_80_mgd"],
        fut["upper_80_mgd"],
        alpha=0.2,
        label="Approx. 80% Interval",
    )
    plt.title("30-Day Future Demand Forecast")
    plt.xlabel("Date")
    plt.ylabel("Daily Demand (MGD)")
    plt.legend()
    plt.tight_layout()
    fig.savefig(
        screenshot_dir / "02-future-forecast.png",
        dpi=160,
    )
    plt.close(fig)

    top = feature_importance.head(10).sort_values(
        "importance",
        ascending=True,
    )
    fig = plt.figure(figsize=(10, 6))
    plt.barh(top["feature"], top["importance"])
    plt.title("Top Forecast Model Features")
    plt.xlabel("Random Forest Feature Importance")
    plt.tight_layout()
    fig.savefig(
        screenshot_dir / "03-feature-importance.png",
        dpi=160,
    )
    plt.close(fig)

    monthly = monthly_summary.copy()
    monthly = monthly.tail(12)
    fig = plt.figure(figsize=(12, 6))
    plt.plot(
        monthly["month"],
        monthly["avg_actual_demand_mgd"],
        marker="o",
    )
    plt.title("Monthly Average Demand Trend")
    plt.xlabel("Month")
    plt.ylabel("Average Daily Demand (MGD)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    fig.savefig(
        screenshot_dir / "04-monthly-demand-trend.png",
        dpi=160,
    )
    plt.close(fig)
