from __future__ import annotations

import numpy as np
import pandas as pd


def validate_source_data(df: pd.DataFrame) -> None:
    required = {
        "date",
        "temperature_f",
        "rainfall_in",
        "is_weekend",
        "is_holiday",
        "daily_demand_mgd",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Source dataset is empty.")

    if df["date"].isna().any():
        raise ValueError("Date contains missing values.")

    numeric = [
        "temperature_f",
        "rainfall_in",
        "is_weekend",
        "is_holiday",
        "daily_demand_mgd",
    ]
    if df[numeric].isna().any().any():
        raise ValueError("Numeric source fields contain missing values.")

    if (df["rainfall_in"] < 0).any():
        raise ValueError("Rainfall cannot be negative.")

    if (df["daily_demand_mgd"] <= 0).any():
        raise ValueError("Demand must be positive.")


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build calendar, seasonal, lag, and rolling-window features.

    Rolling features use shift(1), so today's target is never used
    to create today's predictor values.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="raise")
    out = out.sort_values("date").reset_index(drop=True)

    out["day_of_week"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    out["day_of_year"] = out["date"].dt.dayofyear
    out["trend_day"] = np.arange(len(out))

    out["sin_doy"] = np.sin(
        2 * np.pi * out["day_of_year"] / 365.25
    )
    out["cos_doy"] = np.cos(
        2 * np.pi * out["day_of_year"] / 365.25
    )

    target = out["daily_demand_mgd"]
    out["lag_1"] = target.shift(1)
    out["lag_7"] = target.shift(7)
    out["rolling_7"] = target.shift(1).rolling(7).mean()
    out["rolling_28"] = target.shift(1).rolling(28).mean()

    return out
