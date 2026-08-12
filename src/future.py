from __future__ import annotations

import numpy as np
import pandas as pd


def _holiday_flag(date: pd.Timestamp) -> int:
    return int(
        (date.month == 1 and date.day == 1)
        or (date.month == 7 and date.day == 4)
        or (date.month == 12 and date.day == 25)
    )


def build_future_weather_normals(
    history: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Estimate future exogenous inputs from historical calendar-day normals.

    In a production system, these fields could be replaced by an actual
    weather forecast feed.
    """
    hist = history.copy()
    hist["date"] = pd.to_datetime(hist["date"])
    hist["month"] = hist["date"].dt.month
    hist["day"] = hist["date"].dt.day

    rows = []
    for date in future_dates:
        matching = hist[
            (hist["month"] == date.month)
            & (hist["day"] == date.day)
        ]

        if matching.empty:
            matching = hist[hist["month"] == date.month]

        rows.append(
            {
                "date": date,
                "temperature_f": float(
                    matching["temperature_f"].mean()
                ),
                "rainfall_in": float(
                    matching["rainfall_in"].mean()
                ),
                "is_weekend": int(date.dayofweek >= 5),
                "is_holiday": _holiday_flag(date),
            }
        )

    return pd.DataFrame(rows)


def recursive_future_forecast(
    model,
    history: pd.DataFrame,
    future_exogenous: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    residual_std: float,
) -> pd.DataFrame:
    history = history.copy()
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_history = history[target_column].astype(float).tolist()
    base_trend = len(history)

    predictions = []

    for step, row in future_exogenous.reset_index(drop=True).iterrows():
        date = pd.Timestamp(row["date"])
        day_of_year = date.dayofyear

        feature_row = {
            "temperature_f": float(row["temperature_f"]),
            "rainfall_in": float(row["rainfall_in"]),
            "is_weekend": int(row["is_weekend"]),
            "is_holiday": int(row["is_holiday"]),
            "day_of_week": int(date.dayofweek),
            "month": int(date.month),
            "trend_day": base_trend + step,
            "sin_doy": float(
                np.sin(2 * np.pi * day_of_year / 365.25)
            ),
            "cos_doy": float(
                np.cos(2 * np.pi * day_of_year / 365.25)
            ),
            "lag_1": target_history[-1],
            "lag_7": target_history[-7],
            "rolling_7": float(np.mean(target_history[-7:])),
            "rolling_28": float(np.mean(target_history[-28:])),
        }

        X = pd.DataFrame(
            [[feature_row[col] for col in feature_columns]],
            columns=feature_columns,
        )
        forecast = float(model.predict(X)[0])
        target_history.append(forecast)

        # Approximate empirical 80% interval based on OOB residual spread.
        margin = 1.2816 * residual_std

        predictions.append(
            {
                "date": date,
                "forecast_mgd": forecast,
                "lower_80_mgd": max(0.0, forecast - margin),
                "upper_80_mgd": forecast + margin,
                "temperature_normal_f": feature_row[
                    "temperature_f"
                ],
                "rainfall_normal_in": feature_row["rainfall_in"],
            }
        )

    return pd.DataFrame(predictions)
