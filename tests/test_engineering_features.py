# ============== ENGINEERING FEATURES TEST PIPELINE =================== #
"""
THIS IS TO VERIFY THAT EACH PYTHON MODULES FOR FEATURE ENGINEERING WORKS WELL AND PRODUCES A VALID MODELING DATASET.
THESE TESTS WILL EVENTUALLY BE EXECUTED AUTOMATICALLY BY:
- GITHUB ACTIONS
- PYTEST
EVERYTIME CODE IS PUSHED.
"""

"""
TESTS FOR FEATURE ENGINEERING PIPELINE.
"""

# IMPORT LIBRARIES AND DEPENDENCIES
import numpy as np
import pandas as pd
from stock_forecast_project.data_loader import load_stock_data
from stock_forecast_project.feature_eng_pipeline import building_features


# DEFINE THE TICKER AND PERIOD - CONFIGURATION FOR TESTING
TEST_TICKER = "META"
PERIOD_SELECTED = 10

# ====== TEST MODULES ====== #
def get_feature_dataset():

    df = load_stock_data(
        ticker=TEST_TICKER
    )

    END_DATE = df["date"].max()

    START_DATE = (
        END_DATE
        - pd.DateOffset(years=PERIOD_SELECTED)
    )

    df = (
        df.loc[
            df["date"] >= START_DATE
        ]
        .copy()
    ).reset_index(drop=True)

    return building_features(df)

# TEST 01
def test_returns_dataframe():

    features_df = get_feature_dataset()

    assert isinstance(
        features_df,
        pd.DataFrame
    )

# TEST 02
def test_dataset_not_empty():

    features_df = get_feature_dataset()

    assert not features_df.empty

# TEST 03
def test_stock_return_column_exists():

    features_df = get_feature_dataset()

    assert (
        "stock_return"
        in features_df.columns
    )

# TEST 04
def test_log_stock_return_exists():

    features_df = get_feature_dataset()

    assert (
        "log_stock_return"
        in features_df.columns
    )

# TEST 05
def test_lag_features_exist():

    features_df = get_feature_dataset()

    lag_columns = [
        "stock_return_lag_1",
        "stock_return_lag_2",
        "stock_return_lag_3",
        "stock_return_lag_5",
        "stock_return_lag_10",
    ]

    for column in lag_columns:

        assert (
            column
            in features_df.columns
        )

# TEST 06
def test_rolling_features_exist():

    features_df = get_feature_dataset()

    rolling_columns = [
        "rolling_mean_5",
        "rolling_mean_10",
        "rolling_mean_20",
        "rolling_std_5",
        "rolling_std_10",
        "rolling_std_20",
    ]

    for column in rolling_columns:

        assert (
            column
            in features_df.columns
        )

# TEST 07
def test_rsi_indicator_exists():

    features_df = get_feature_dataset()

    assert (
        "rsi_indicator"
        in features_df.columns
    )

# TEST 08
def test_macd_indicator_exists():

    features_df = get_feature_dataset()

    assert (
        "macd_indicator"
        in features_df.columns
    )

# TEST 09
def test_target_exists():

    features_df = get_feature_dataset()

    assert (
        "next_day_return"
        in features_df.columns
    )

# TEST 10
def test_no_missing_values():

    features_df = get_feature_dataset()

    assert (
        features_df
        .isnull()
        .sum()
        .sum()
        == 0
    )

# TEST 11
def test_target_not_all_zero():

    features_df = get_feature_dataset()

    assert (
        features_df["stock_return"]
        .abs()
        .sum()
        > 0
    )

# TEST 12
def test_no_infinite_values():
    """
    VERIFY THAT NO INFINITE VALUES EXIST IN THE ENGINEERED DATASET
    """

    features_df = get_feature_dataset()

    NUMERIC_DF = (
        features_df
        .select_dtypes(include="number")
    )

    INF_MASK = np.isinf(
        NUMERIC_DF.to_numpy()
    )

    assert not INF_MASK.any(), ("ENGINEERED DATASET CONTAINS INFINITE VALUES")