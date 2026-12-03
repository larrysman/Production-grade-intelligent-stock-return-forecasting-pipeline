## ====================== TRAINING AND EVALUATING THE BASELINE MODELS - ORCHESTRATOR ========================= ##

"""
TRAIN AND EVALUATE BASELINE FORECASTING MODELS.

Example
-------
run from the terminal: python scripts/train_baseline.py --ticker MSFT
"""

# IMPORT LIBRARIES AND DEPENDENCIES
from argparse import ArgumentParser
from pathlib import Path
import pandas as pd

from stock_forecast_project.data_loader import (
    load_stock_data
)

from stock_forecast_project.feature_eng_pipeline import (
    building_features
)

from stock_forecast_project.baseline import (
    persistence_forecast_baseline,
    historical_mean_forecast_baseline,
    rolling_mean_forecast_baseline
)

from stock_forecast_project.metrics import (
    calculate_metrics,
)


# CONSTANT VARIABLE
PERIOD_SELECTED = 10
# TARGET_COLUMN = "stock_return"
TARGET_COLUMN = "next_day_return"
# PERSISTENCE COLUMN FOR PREDICTION
COL_PERSISTENCE = "stock_return_lag_1"
# ROLLING MEAN WINDOW COLUMN FOR PREDICTION
ROLLING_WINDOW_COLUMN = "rolling_mean_20"


# ===== FOLDER PATH ======================================
try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except NameError:
    PROJECT_ROOT = Path.cwd().parent

RESULTS_DIR = (
    PROJECT_ROOT
    /"reports"
    /"results"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ========== PARSER EXECUTABLE MODULES =========== #
def parse_args():
    parser = ArgumentParser(
        description="TRAINING BASELINE FORECASTING MODELS"
    )

    parser.add_argument(
        "--ticker",
        required=True,
        type=str,
        help="STOCK TICKER SYMBOL EXAMPLE (MSFT, AAPL, NVDA, TSLA...)"
    )

    return parser.parse_args()


# ========= DATA LOADER ========== #
def prepare_data(
    ticker: str,
):
    df = load_stock_data(
        ticker=ticker
    )

    # USE THE SAME 10-YEAR WINDOW
    END_DATE = df["date"].max()

    START_DATE = (
        END_DATE - pd.DateOffset(years=PERIOD_SELECTED)
    )

    df = (
        df.loc[
            df["date"] >= START_DATE
        ]
        .copy()
    ).reset_index(drop=True)

    return building_features(df)


# ========= TIME SERIES DATA SPLIT =============== #
def train_test_timeseries_split(
    df,
    train_size: float = 0.8,
):

    split_idx = int(
        len(df) * train_size
    )

    train_df = df.iloc[:split_idx]

    test_df = df.iloc[split_idx:]

    return train_df, test_df


# ============== EXECUTABLE MODULES ============= #
def main():
    args = parse_args()
    features_df = prepare_data(
        ticker=args.ticker
    )

    train_df, test_df = (
        train_test_timeseries_split(
            features_df
        )
    )

    results = []

    # ==========================
    # PERSISTENCE BASELINE MODEL
    # ==========================

    persistence_pred = (
        test_df[COL_PERSISTENCE]
    )

    persistence_metrics = (
        calculate_metrics(
            test_df[TARGET_COLUMN],
            persistence_pred,
        )
    )

    persistence_metrics[
        "model"
    ] = "Persistence_Baseline"

    results.append(
        persistence_metrics
    )

    # ========================
    # HISTORICAL MEAN BASELINE
    # ========================

    historical_mean_pred = (
        historical_mean_forecast_baseline(
            y_train=train_df[
                TARGET_COLUMN
            ],
            y_test=test_df[
                TARGET_COLUMN
            ],
        )
    )

    historical_mean_metrics = (
        calculate_metrics(
            test_df[TARGET_COLUMN],
            historical_mean_pred,
        )
    )

    historical_mean_metrics[
        "model"
    ] = "Historical_Mean_Baseline"

    results.append(
        historical_mean_metrics
    )

    # ===========================
    # ROLLING MEAN FORECAST MODEL
    # ===========================

    rolling_mean_pred = (
        test_df[ROLLING_WINDOW_COLUMN]
    )

    rolling_mean_metrics = (
        calculate_metrics(
            test_df[TARGET_COLUMN],
            rolling_mean_pred,
        )
    )

    rolling_mean_metrics[
        "model"
    ] = "Rolling_Mean_Baseline"

    results.append(
        rolling_mean_metrics
    )

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df[
        [
            "model",
            "mae",
            "rmse",
            "r2",
            "direction_accuracy",
        ]
    ]

    output_file = (
        RESULTS_DIR
        /f"{args.ticker.upper()}_baseline_metrics.csv"
    )

    results_df.to_csv(
        output_file,
        index=False,
    )

    print(
        "\nBASELINE RESULTS: "
    )

    print(results_df)

    print(
        f"\nSaved to:\n{output_file}"
    )


if __name__ == "__main__":
    main()