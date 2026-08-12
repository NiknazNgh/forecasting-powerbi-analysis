import pytest

from src.modeling import evaluate_forecast


def test_perfect_forecast_metrics():
    actual = [10, 20, 30]
    predicted = [10, 20, 30]

    metrics = evaluate_forecast(actual, predicted)

    assert metrics.mae == pytest.approx(0.0)
    assert metrics.rmse == pytest.approx(0.0)
    assert metrics.mape_pct == pytest.approx(0.0)
    assert metrics.r2 == pytest.approx(1.0)


def test_forecast_metrics_are_positive_when_errors_exist():
    metrics = evaluate_forecast(
        [10, 20, 30],
        [9, 18, 33],
    )

    assert metrics.mae > 0
    assert metrics.rmse > 0
    assert metrics.mape_pct > 0
