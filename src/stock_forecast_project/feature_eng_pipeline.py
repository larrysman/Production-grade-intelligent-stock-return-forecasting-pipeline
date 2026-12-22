# STAGE 03 - ORCHESTRATION PIPELINE FOR FEATURE ENGINEERING
"""
FEATURE ENGINEERING PIPELINE
"""

# IMPORT LIBRARIES AND DEPENDENCIES
import numpy as np
import pandas as pd

from stock_forecast_project.data_loader import load_stock_data
from stock_forecast_project.feature_engineering import (
    add_stock_return_features,
    add_lag_stock_return_features,
    add_rolling_features,
    add_rsi_indicator,
    add_macd_indicator
)

# CONSTANT VARIABLES
COL_OF_INTEREST = "adj_close"
TARGET = "stock_return"
PROJECT_TARGET = "next_day_return"


# BUILDING THE FEATURE DATASET FROM THE FEATURE ENGINEERING TRANSFORMATIONS
def building_features(
        df: pd.DataFrame,
        for_prediction: bool=False
) -> pd.DataFrame:

    df = df.copy()
    df = add_stock_return_features(df)
    df = add_lag_stock_return_features(df)
    df = add_rolling_features(df)
    df = add_rsi_indicator(df)
    df = add_macd_indicator(df)

    # DEFINING THE COLUMN FOR THE PROJECT TARGET - NEXT_DAY_RETURN FORECASTING
    # df[PROJECT_TARGET] = (
    #     df[TARGET]
    #     .shift(-1)
    # )

    # TRAINING DATASET
    if not for_prediction:
        df[PROJECT_TARGET] = (df[TARGET].shift(-1))
    # FORECASTING DATASET - FUTURE TARGET IS NOT REQUIRED FOR PREDICTION
    else:
        df = df.drop(columns=[PROJECT_TARGET], errors="ignore")

    # REMOVE ROWS CREATED BY ROLLING WINDOWS, LAGGING, AND SHIFTING OPERATIONS
    df = df.dropna().reset_index(drop=True)
    
    # REMOVE ROWS WITH INVALID OR INFINITE NUMERICAL VALUES
    # df = (df.replace([np.inf, -np.inf],np.nan).dropna().reset_index(drop=True))

    df = df.replace([np.inf, -np.inf], np.nan)
    
    # REMOVE ROWS WITH INVALID OBSERVATIONS OR  MISSING VALUES
    df = (df.dropna().reset_index(drop=True))

    return df

# if __name__ == "__main__":
#     ticker = input("Enter the stock market name (MSFT, AAPL, NVDA, TSLA...): ")
#     print(f"Downloading the {ticker} stock dataset...")
#     df = load_stock_data(ticker=ticker)
#     df = building_features(df)
#     print(df.columns.tolist())
#     print(f"The shape of the downloaded {ticker.upper()} stock dataset is {df.shape}.")
#     print(df.head())


# VERSION 2
"""
THIS VERSION LOAD THE STOCK DATASET AND SELECT A 10-YEAR PERIOD UNTIL THE CURRENT DAY
"""
def building_features_v2(ticker: str, df: pd.DataFrame, year_selected: int, for_prediction: bool=False) -> pd.DataFrame:

    df = load_stock_data(ticker=ticker)

    END_DATE = df["date"].max()

    START_DATE = (END_DATE - pd.DateOffset(years=year_selected))

    df = (df.loc[df["date"] >= START_DATE].copy()).reset_index(drop=True)
    
    df = add_stock_return_features(df)
    df = add_lag_stock_return_features(df)
    df = add_rolling_features(df)
    df = add_rsi_indicator(df)
    df = add_macd_indicator(df)

    # DEFINING THE COLUMN FOR THE PROJECT TARGET - NEXT_DYA_RETURN FORECASTING
    df[PROJECT_TARGET] = (
        df[TARGET]
        .shift(-1)
    )

    df = df.dropna().reset_index(drop=True)

    return df

# if __name__ == "__main__":
#     ticker = input("Enter the stock market name (MSFT, AAPL, NVDA, TSLA...): ")
#     print(f"Downloading the {ticker} stock dataset...")
#     df = building_features_v2(ticker=ticker, df=df, year_selected=10)
#     print(df.columns.tolist())
#     print(f"The shape of the downloaded {ticker.upper()} stock dataset is {df.shape}.")
#     print(df.head())