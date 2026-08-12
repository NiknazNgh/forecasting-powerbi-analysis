from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_demand(
    start: str = "2024-01-01",
    end: str = "2026-06-30",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate fictional daily utility demand with weather, calendar,
    trend, seasonality, and random operational variation.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)

    day_of_year = dates.dayofyear.to_numpy()
    trend = np.arange(n)

    temperature = (
        67
        + 23 * np.sin(2 * np.pi * (day_of_year - 110) / 365.25)
        + rng.normal(0, 5, n)
    )

    rain_probability = (
        0.17
        + 0.06 * np.sin(2 * np.pi * (day_of_year - 20) / 365.25) ** 2
    )
    rain_event = rng.random(n) < rain_probability
    rainfall = np.where(rain_event, rng.gamma(1.5, 0.35, n), 0)
    rainfall = np.clip(rainfall, 0, 2.5)

    is_weekend = (dates.dayofweek >= 5).astype(int)
    is_holiday = (
        ((dates.month == 1) & (dates.day == 1))
        | ((dates.month == 7) & (dates.day == 4))
        | ((dates.month == 12) & (dates.day == 25))
    ).astype(int)

    heat_effect = np.maximum(temperature - 72, 0)
    cold_effect = np.maximum(50 - temperature, 0)
    annual_pattern = 2.0 * np.sin(
        2 * np.pi * (day_of_year - 150) / 365.25
    )

    demand = (
        39
        + 0.0045 * trend
        + 0.22 * heat_effect
        - 0.05 * cold_effect
        + annual_pattern
        - 1.4 * is_weekend
        - 2.1 * rainfall
        - 1.8 * is_holiday
        + rng.normal(0, 1.1, n)
    )

    event_flag = (rng.random(n) < 0.015).astype(int)
    demand += event_flag * rng.normal(3.0, 0.7, n)

    return pd.DataFrame(
        {
            "date": dates,
            "temperature_f": np.round(temperature, 1),
            "rainfall_in": np.round(rainfall, 2),
            "is_weekend": is_weekend,
            "is_holiday": is_holiday,
            "daily_demand_mgd": np.round(demand, 2),
        }
    )
