# BASELINE MODELS PIPELINE

"""
IMPLEMENT ALL BENCHMARK FORECASTING MODELS - BASELINE MODELS
"""

# IMPORT LIBRARIES
import numpy as np
import pandas as pd

# TARGET COLUMN OR PREDICTED COLUMN
# TARGET_COLUMN = "stock_return"
TARGET_COLUMN = "next_day_return"
ROLLING_WINDOW = 20

# PERSISTENCE FORECAST: FORECAST TOMORROW'S STOCK RETURN USING YESTERDAY'S STOCK RETURN

def persistence_forecast_baseline(
        df: pd.DataFrame
) -> pd.Series:
    """
    PERSISTENCE FORECAST

    FORECAST: r(t+1) = r(t)

    Parameters
    ----------
    df: pd.DataFrame

    Returns
    ---------
    pd.Series
    """

    return (df[TARGET_COLUMN].shift(1))


# HISTORICAL MEAN FORECAST: PREDICT A CONSTANT EQUAL TO THE HISTORICAL AVERAGE

def historical_mean_forecast_baseline(
    y_train: pd.Series,
    y_test: pd.Series
) -> np.ndarray:
    """
    HISTORICAL MEAN FORECAST

    Parameters
    ----------
    y_train : pd.Series

    y_test : pd.Series

    Returns
    -------
    np.ndarray
    """

    mean_return = y_train.mean()

    predictions = np.repeat(
        mean_return,
        len(y_test),
    )

    return predictions


# ROLLING MEAN FORECAST: USE ROLLING AVERAGE RETURNS

def rolling_mean_forecast_baseline(
    df: pd.DataFrame,
    window: int = ROLLING_WINDOW,
) -> pd.Series:
    """
    ROLLLING MEAN FORECAST

    Parameters
    ----------
    df: pd.DataFrame

    window: int

    Returns
    -------
    pd.Series
    """

    return (
        df[TARGET_COLUMN]
        .rolling(window=window)
        .mean()
    )
