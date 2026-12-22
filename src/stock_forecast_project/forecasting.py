# STAGE 8.1 ==================== STOCK RETURN FORECASTING PIPELINE ======================= #

"""
STOCK RETURN FORECASTING

OBJECTIVE

I have already developed the components necessary to train, optimize, evaluate, and explain our machine learning models.
This stage focuses on using the selected champion model to generate forecasts for future stock returns.

The forecasting workflow will be:
- Load historical data for a selected ticker.
- Generate the required predictive features.
- Select the latest available observation.
- Load the trained champion model.
- Predict the next trading session's stock return.
- Interpret the predicted direction.
- Save the forecast with relevant metadata.

PURPOSE

This module will be responsible for:
- Validating input features.
- Generating the forecast (next-session return).
- Interpreting the predicted direction.

Compatible with trained:
- Random Forest
- XGBoost
- LightGBM
- CatBoost

"""

# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================

import numpy as np
import pandas as pd


# =============================================================================
# VALIDATE FORECASTING FEATURES
# =============================================================================

def validate_forecast_features(
    trained_model,
    X_latest: pd.DataFrame,
):
    """
    Validate the feature matrix used for generating a forecast

    Parameters
    ----------
    trained_model: a trained model

    X_latest: pd.DataFrame
        features df for the future forecasting
    """

    # VALIDATE DATAFRAME
    if not isinstance(X_latest, pd.DataFrame):
        raise TypeError("X_LATEST MUST BE A PANDAS DATAFRAME")

    if X_latest.empty:
        raise ValueError("FORECAST FEATURE DATAFRAME CANNOT BE EMPTY")

    if len(X_latest) != 1:
        raise ValueError("X_LATEST MUST CONTAIN EXACTLY ONE OBSERVATION")

    if not X_latest.columns.is_unique:
        raise ValueError("FEATURE COLUMN NAMES MUST BE UNIQUE")

    if X_latest.isna().any().any():
        raise ValueError("FORECAST FEATURES CONTAIN MISSING VALUES")

    if not np.isfinite(
        X_latest.to_numpy(dtype=float)
    ).all():
        raise ValueError("FORECAST FEATURES CONTAIN NON-FINITE VALUES")

    
    # CHECK FEATURE NAMES AND ORDER
    if hasattr(trained_model, "feature_names_in_"):

        expected_features = list(trained_model.feature_names_in_)

        actual_features = X_latest.columns.tolist()

        if actual_features != expected_features:
            raise ValueError("FORECAST FEATURES DO NOT MATCH THE TRAINED MODEL'S FEATURE NAMES AND ORDER")

    # CHECK NUMBER OF FEATURES
    if hasattr(trained_model, "n_features_in_"):

        if X_latest.shape[1] != trained_model.n_features_in_:
            raise ValueError("NUMBER OF FORECAST FEATURES DOES NOT MATCH THE TRAINED MODEL")

    return X_latest


# =============================================================================
# GENERATE STOCK RETURN FORECAST
# =============================================================================

def generate_return_forecast(
    trained_model,
    X_latest: pd.DataFrame
) -> float:
    """
    Predict the next trading session's stock return using a trained model

    Returns
    -------
    float
        Predicted next-session return.
    """

    # VALIDATE FORECAST FEATURES
    X_latest = validate_forecast_features(
        trained_model=trained_model,
        X_latest=X_latest
    )

    # GENERATE PREDICTION
    forecast = trained_model.predict(X_latest)

    forecast = np.asarray(forecast)

    if forecast.size != 1:
        raise ValueError("MODEL MUST RETURN EXACTLY ONE FORECAST")

    predicted_return = float(forecast.item())

    if not np.isfinite(predicted_return):
        raise ValueError("MODEL GENERATED AN INVALID FORECAST")

    return predicted_return


# =============================================================================
# INTERPRET FORECAST DIRECTION
# =============================================================================

def interpret_forecast_direction(
    predicted_return: float
) -> str:
    """
    Interpret the direction of the predicted next-day return

    Returns
    -------
    str
        UP, DOWN, or FLAT.
    """

    if not np.isfinite(predicted_return):
        raise ValueError("PREDICTED RETURN MUST BE FINITE")

    if predicted_return > 0:
        return "UP⬆️"

    elif predicted_return < 0:
        return "DOWN⬇️"

    else:
        return "FLAT➡️"