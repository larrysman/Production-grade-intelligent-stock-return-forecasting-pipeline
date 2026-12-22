# STAGE 8 ======================= TEST THE FORECASTING MODULE ======================== #

"""
TEST STOCK RETURN FORECASTING PIPELINE

THE GOAL IS TO TEST:

Historical Stock Data
    ↓
Forecast Feature Engineering
    ↓
Latest Observation Selection
    ↓
Trained Model Loading
    ↓
Feature Validation
    ↓
Return Prediction
    ↓
Forecast Direction
    ↓
Complete Forecasting Pipeline

AND ALL WORKS CORRECTLY.

The tests use an existing trained model.

NO MODEL TRAINING OR OPTIMIZATION IS PERFORMED

To run on the terminal:
pytest tests/test_forecasting.py -v
uv run pytest tests/test_forecasting.py -v
pytest tests/test_forecasting.py::test_generate_return_forecast -v
"""

# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================

from functools import lru_cache
import numpy as np
import pandas as pd
import pytest

from stock_forecast_project.model_utils import (
    load_trained_model,
)

from stock_forecast_project.forecasting import (
    validate_forecast_features,
    generate_return_forecast,
    interpret_forecast_direction,
)

from stock_forecast_project.forecast_pipeline import (
    prepare_forecast_dataset,
    get_latest_forecast_features,
    run_forecast_pipeline,
)


# =============================================================================
# TEST CONFIGURATION
# =============================================================================

TEST_TICKER = "MSFT"

TEST_MODEL = "random_forest"

TEST_VERSION = "v2"

PERIOD_SELECTED = 10


# =============================================================================
# PREPARE FORECASTING DATASET
# =============================================================================

@lru_cache(maxsize=1)
def get_test_forecast_dataset():
    """
    Prepare the forecasting dataset
    using the existing pipeline.
    """

    feature_df = prepare_forecast_dataset(
        ticker=TEST_TICKER,
        period_selected=PERIOD_SELECTED,
    )

    return feature_df


# =============================================================================
# LOAD TRAINED MODEL
# =============================================================================

@lru_cache(maxsize=1)
def get_test_model():
    """
    Load the existing trained model.

    No additional training is performed.
    """

    model = load_trained_model(
        model_name=TEST_MODEL,
        version=TEST_VERSION,
        ticker=TEST_TICKER,
    )

    return model


# =============================================================================
# PREPARE LATEST FORECAST FEATURES
# =============================================================================

@lru_cache(maxsize=1)
def get_test_latest_features():
    """
    Extract the latest observation
    using the trained model.
    """

    feature_df = get_test_forecast_dataset()

    trained_model = get_test_model()

    X_latest, observation_date = (
        get_latest_forecast_features(
            feature_df=feature_df,
            trained_model=trained_model,
        )
    )

    return X_latest, observation_date


# =============================================================================
# TEST FORECAST DATASET PREPARATION
# =============================================================================

# TEST 01
def test_prepare_forecast_dataset():

    feature_df = get_test_forecast_dataset()

    assert isinstance(
        feature_df,
        pd.DataFrame,
    )

    assert not feature_df.empty

    assert "date" in feature_df.columns

    assert "next_day_return" not in feature_df.columns


# =============================================================================
# TEST LATEST OBSERVATION SELECTION
# =============================================================================

# TEST 02
def test_latest_forecast_observation():

    feature_df = get_test_forecast_dataset()

    X_latest, observation_date = (
        get_test_latest_features()
    )

    assert len(X_latest) == 1

    assert (
        pd.Timestamp(observation_date)
        == pd.Timestamp(feature_df["date"].max())
    )

    assert "date" not in X_latest.columns

    assert "next_day_return" not in X_latest.columns


# =============================================================================
# TEST TRAINED MODEL LOADING
# =============================================================================

# TEST 03
def test_load_forecast_model():

    trained_model = get_test_model()

    assert trained_model is not None

    assert hasattr(
        trained_model,
        "predict",
    )


# =============================================================================
# TEST FORECAST FEATURE CONSISTENCY
# =============================================================================

# TEST 04
def test_forecast_feature_consistency():

    trained_model = get_test_model()

    X_latest, _ = get_test_latest_features()

    validated_features = (
        validate_forecast_features(
            trained_model=trained_model,
            X_latest=X_latest,
        )
    )

    assert isinstance(
        validated_features,
        pd.DataFrame,
    )

    assert len(validated_features) == 1

    assert not validated_features.isna().any().any()

    assert np.isfinite(
        validated_features.to_numpy(dtype=float)
    ).all()

    if hasattr(trained_model, "feature_names_in_"):

        assert (
            validated_features.columns.tolist()
            == list(trained_model.feature_names_in_)
        )

    if hasattr(trained_model, "n_features_in_"):

        assert (
            validated_features.shape[1]
            == trained_model.n_features_in_
        )


# =============================================================================
# TEST RETURN FORECAST GENERATION
# =============================================================================

# TEST 05
def test_generate_return_forecast():

    trained_model = get_test_model()

    X_latest, _ = get_test_latest_features()

    predicted_return = (
        generate_return_forecast(
            trained_model=trained_model,
            X_latest=X_latest,
        )
    )

    assert isinstance(
        predicted_return,
        float,
    )

    assert np.isfinite(
        predicted_return
    )


# =============================================================================
# TEST FORECAST DIRECTION
# =============================================================================

# TEST 06
def test_forecast_direction():

    assert (
        interpret_forecast_direction(0.01)
        == "UP⬆️"
    )

    assert (
        interpret_forecast_direction(-0.01)
        == "DOWN⬇️"
    )

    assert (
        interpret_forecast_direction(0.0)
        == "FLAT➡️"
    )


# =============================================================================
# TEST INVALID FORECAST FEATURES
# =============================================================================

# TEST 07
def test_invalid_forecast_features():

    trained_model = get_test_model()

    X_latest, _ = get_test_latest_features()

    # CREATE A COPY WITH A MISSING VALUE

    invalid_features = X_latest.copy()

    invalid_features.iloc[0, 0] = np.nan

    with pytest.raises(ValueError):

        validate_forecast_features(
            trained_model=trained_model,
            X_latest=invalid_features,
        )


# =============================================================================
# TEST MULTIPLE FORECAST OBSERVATIONS
# =============================================================================

# TEST 08
def test_multiple_forecast_observations():

    trained_model = get_test_model()

    X_latest, _ = get_test_latest_features()

    # FORECASTING REQUIRES EXACTLY ONE OBSERVATION
    multiple_features = pd.concat(
        [X_latest, X_latest],
        ignore_index=True,
    )

    with pytest.raises(ValueError):

        validate_forecast_features(
            trained_model=trained_model,
            X_latest=multiple_features,
        )


# =============================================================================
# TEST COMPLETE FORECASTING PIPELINE
# =============================================================================

# TEST 09
def test_run_forecast_pipeline():

    forecast_result = run_forecast_pipeline(
        ticker=TEST_TICKER,
        model_name=TEST_MODEL,
        version=TEST_VERSION,
        period_selected=PERIOD_SELECTED,
    )

    assert isinstance(
        forecast_result,
        dict,
    )

    assert forecast_result["ticker"] == TEST_TICKER

    assert forecast_result["model"] == TEST_MODEL

    assert forecast_result["version"] == TEST_VERSION

    assert forecast_result["forecast_horizon"] == (
        "next_trading_session"
    )

    assert forecast_result["forecast_direction"] in [
        "UP⬆️",
        "DOWN⬇️",
        "FLAT➡️",
    ]

    assert np.isfinite(
        forecast_result["predicted_return"]
    )

    assert np.isclose(
        forecast_result["predicted_return_pct"],
        forecast_result["predicted_return"] * 100,
    )


# =============================================================================
# TEST FORECAST OUTPUT CONSISTENCY
# =============================================================================

# TEST 10
def test_forecast_output_consistency():

    trained_model = get_test_model()

    X_latest, observation_date = (
        get_test_latest_features()
    )

    predicted_return = generate_return_forecast(
        trained_model=trained_model,
        X_latest=X_latest,
    )

    forecast_result = run_forecast_pipeline(
        ticker=TEST_TICKER,
        model_name=TEST_MODEL,
        version=TEST_VERSION,
        period_selected=PERIOD_SELECTED,
    )

    assert np.isclose(
        predicted_return,
        forecast_result["predicted_return"],
    )

    assert (
        forecast_result["observation_date"]
        == pd.Timestamp(observation_date).strftime("%Y-%m-%d")
    )

    assert (
        forecast_result["forecast_direction"]
        == interpret_forecast_direction(predicted_return)
    )