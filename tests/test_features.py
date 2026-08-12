import pandas as pd
import pytest

from src.data_generation import generate_synthetic_demand
from src.features import create_features, validate_source_data


def test_feature_lags_do_not_use_current_target():
    df = generate_synthetic_demand(
        start="2026-01-01",
        end="2026-02-15",
    )
    featured = create_features(df)

    assert featured.loc[7, "lag_1"] == pytest.approx(
        df.loc[6, "daily_demand_mgd"]
    )
    assert featured.loc[7, "lag_7"] == pytest.approx(
        df.loc[0, "daily_demand_mgd"]
    )


def test_validation_rejects_negative_rainfall():
    df = generate_synthetic_demand(
        start="2026-01-01",
        end="2026-01-10",
    )
    df.loc[0, "rainfall_in"] = -1

    with pytest.raises(ValueError):
        validate_source_data(df)
