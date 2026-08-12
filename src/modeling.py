from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


@dataclass
class ForecastMetrics:
    mae: float
    rmse: float
    mape_pct: float
    r2: float


def train_random_forest(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    random_state: int = 42,
) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        max_features=0.8,
        bootstrap=True,
        oob_score=True,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(train_df[feature_columns], train_df[target_column])
    return model


def evaluate_forecast(
    actual: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> ForecastMetrics:
    actual_arr = np.asarray(actual, dtype=float)
    pred_arr = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual_arr, pred_arr)
    rmse = mean_squared_error(actual_arr, pred_arr) ** 0.5
    mape = np.mean(
        np.abs((actual_arr - pred_arr) / actual_arr)
    ) * 100
    r2 = r2_score(actual_arr, pred_arr)

    return ForecastMetrics(
        mae=float(mae),
        rmse=float(rmse),
        mape_pct=float(mape),
        r2=float(r2),
    )


def calculate_oob_residual_std(
    model: RandomForestRegressor,
    y_train: pd.Series,
) -> float:
    oob = np.asarray(model.oob_prediction_, dtype=float)
    actual = np.asarray(y_train, dtype=float)
    mask = np.isfinite(oob)
    residuals = actual[mask] - oob[mask]
    return float(np.std(residuals, ddof=1))


def feature_importance_table(
    model: RandomForestRegressor,
    feature_columns: list[str],
) -> pd.DataFrame:
    return (
        pd.DataFrame(
            {
                "feature": feature_columns,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
