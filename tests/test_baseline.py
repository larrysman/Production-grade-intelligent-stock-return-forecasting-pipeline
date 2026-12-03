# ============= TEST BASELINE MODELS ================== #

"""
TESTS FOR BASELINE MODELS.
"""

import pandas as pd
from stock_forecast_project.data_loader import (
    load_stock_data
)

from stock_forecast_project.feature_eng_pipeline import (
    building_features
)

from stock_forecast_project.baseline import (
    historical_mean_forecast_baseline
)

from stock_forecast_project.metrics import (
    calculate_metrics,
)


# DEFINE THE TICKER
TEST_TICKER = "MSFT"
PERIOD_SELECTED = 10
# TARGET_COLUMN = "stock_return"
TARGET_COLUMN = "next_day_return"

def get_dataset():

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


def test_feature_dataframe_exists():

    df = get_dataset()

    assert isinstance(
        df,
        pd.DataFrame,
    )


def test_target_exists():

    df = get_dataset()

    assert (
        TARGET_COLUMN
        in df.columns
    )


def test_historical_mean_forecast():

    df = get_dataset()

    split_idx = int(
        len(df) * 0.8
    )

    train_df = df.iloc[:split_idx]

    test_df = df.iloc[split_idx:]

    predictions = (
        historical_mean_forecast_baseline(
            train_df[
                TARGET_COLUMN
            ],
            test_df[
                TARGET_COLUMN
            ],
        )
    )

    assert (
        len(predictions)
        ==
        len(test_df)
    )


def test_metrics_keys():

    y_true = [1, 2, 3]

    y_pred = [1, 2, 2]

    metrics = (
        calculate_metrics(
            y_true,
            y_pred,
        )
    )

    expected = {
        "mae",
        "rmse",
        "r2",
        "direction_accuracy",
    }

    assert (
        expected.issubset(
            metrics.keys()
        )
    )