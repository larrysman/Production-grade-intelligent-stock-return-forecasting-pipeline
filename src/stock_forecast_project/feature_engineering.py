# STAGE 03 - FEATURE ENGINEERING MODULES
"""
CREATE THE STOCK RETURN-BASED FEATURES
"""
# IMPORT LIBRARIES
import numpy as np
import pandas as pd

# CONSTANT VARIABLES
COL_OF_INTEREST = "adj_close"
TARGET = "stock_return"

# SCRIPT 01 - STOCK_RETURNS
"""
CREATE THE STOCK RETURN-BASED FEATURES
"""
def add_stock_return_features(
        df: pd.DataFrame
) -> pd.DataFrame:
    """
    CREATE THE STOCK RETURN BASED FEATURES
    """
    df = df.copy()

    df[TARGET] = (
        df[COL_OF_INTEREST]
        .pct_change()
    )

    df[f"log_{TARGET}"] = (
        df[COL_OF_INTEREST]
        .pipe(
            lambda item: np.log(item/item.shift(1))
        )
    )

    return df


# SCRIPT 02 - LAG_FEATURES
"""
CREATE LAGGED STOCK RETURN FEATURES - FINANCIAL FORECASTING RELIES HEAVILY ON PAST INFORMATION HENCE THE NEED FOR CREATING LAG FEATURES.
In a time-series forecasting project, a lag_features usually contains the past time offsets you want to use as predictors.
"""
def add_lag_stock_return_features(
        df: pd.DataFrame,
        lags: list[int] = [1, 2, 3, 5, 10]
) -> pd.DataFrame:

    df = df.copy()

    for lag in lags:
        df[f"{TARGET}_lag_{lag}"] = (
            df[TARGET]
            .shift(lag)
        )

    return df


# SCRIPT 03 - ROLLING_FEATURES
"""
CREATE TREND AND VOLATILITY SIGNALS
A ROLLING WINDOW COMPUTES STATISTICS OVER THE MOST RECENT N-OBSERVATIONS.
"""
def add_rolling_features(
        df: pd.DataFrame,
        windows: list[int] = [5, 10, 20]
) -> pd.DataFrame:

    df = df.copy()

    for window in windows:
        # ROLLING MEAN
        df[
            f"rolling_mean_{window}"
        ] = (
            df[TARGET]
            .rolling(window)
            .mean()
        )

        # ROLLING VOLATILITY
        df[
            f"rolling_std_{window}"
        ] = (
            df[TARGET]
            .rolling(window)
            .std()
        )
    
    return df


# SCRIPT 04 - TECHNICAL_INDICATORS
"""
RELATIVE STRENGTH INDEX (RSI) AND MOVING AVERAGE CONVERGENCE DIVERGENCE (MACD)
RSI - IS A MOMENTUM INDICATOR AND ANSWERS THE QUESTION: HAS THE STOCK BEEN RISING TOO MUCH OR FALLING TOO MUCH RECENTLY.
RSI RANGE IS BETWEEN 0 AND 100. IF RSI > 70 -> POTENTIALLY OVERBOUGHT, RSI < 30 -> POTENTIALLY OVERSOLD, AND RSI APPROX 50 -> NEUTRAL MOMENTUM

MACD - MEASURES TREND STRENGTH AND MOMENTUM AND ANSWERS THE QUESTION IS THE SHORT-TERM TREND STRONGER OR WEAKER THAN THE LONG-TERM TREND?
"""
# RSI
def add_rsi_indicator(
        df: pd.DataFrame,
        window: int = 14
) -> pd.DataFrame:

    df = df.copy()

    DELTA = df[COL_OF_INTEREST].diff()

    GAIN = DELTA.clip(lower=0)

    LOSS = DELTA.clip(upper=0)

    AVG_GAIN = (
        GAIN
        .rolling(window)
        .mean()
    )

    AVG_LOSS = (
        LOSS
        .rolling(window)
        .mean()
    )

    RS = AVG_GAIN/AVG_LOSS

    df["rsi_indicator"] = (
        100 - (100/(1 + RS))
    )

    return df

# MACD
def add_macd_indicator(
        df: pd.DataFrame
) -> pd.DataFrame:

    df = df.copy()

    EMA_FAST = (
        df[COL_OF_INTEREST]
        .ewm(span=12)
        .mean()
    )

    EMA_SLOW = (
        df[COL_OF_INTEREST]
        .ewm(span=26)
        .mean()
    )

    df["macd_indicator"] = (
        EMA_FAST - EMA_SLOW
    )

    return df