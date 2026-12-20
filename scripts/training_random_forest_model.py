# TRAINING THE RANDOM FOREST MODEL SCRIPTS - PIPELINE ORCHESTRATION 

"""
TRAINING RANDOM FOREST FORECASTING MODEL.

Example
-------
run from the terminal: python scripts/training_random_forest_model.py --ticker MSFT --version v1
"""

# IMPORT LIBRARIES AND DEPENDENCIES
from argparse import ArgumentParser
import pandas as pd

from stock_forecast_project.data_loader import (load_stock_data)
from stock_forecast_project.feature_eng_pipeline import (building_features)
from stock_forecast_project.random_forest import (
    training_random_forest_model,
    prediction_with_random_forest_model
)
from stock_forecast_project.metrics import (calculate_metrics)

from stock_forecast_project.model_utils import (
    splitting_df_into_features_target,
    time_series_train_test_split,
    save_trained_model,
    save_model_metrics
    
)

# YEAR OF INTEREST FOR TRAINING THE MODEL - 10 YEARS
SELECTED_PERIOD = 10
# TRAINING SIZE
TRAINING_SIZE = 0.8

# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def parse_args():

    parser = ArgumentParser(
        description="TRAINING RANDOM FOREST FORECASTING MODEL"
    )

    parser.add_argument(
        "--ticker",
        type=str,
        required=True,
        help="STOCK TICKER SYMBOL EXAMPLE (MSFT, AAPL, GOOGL, TSLA, NVDA, AMZN, META...)"
    )

    parser.add_argument(
        "--version",
        type=str,
        default="v1",
        help="MODEL VERSIONING EXAMPLE (v1, v2, v3...)"
    )

    return parser.parse_args()


# =============================================================================
# LOAD DATA
# =============================================================================

def prepare_dataset(
    ticker: str
):

    df = load_stock_data(
        ticker=ticker
    )

    # SELECT THE RECENT DATA FOR TRAINING - 10-YEAR RESEARCH WINDOW
    end_date = df["date"].max()

    start_date = (
        end_date
        - pd.DateOffset(years=SELECTED_PERIOD)
    )

    df = (
        df.loc[
            df["date"] >= start_date
        ]
        .copy()
    ).reset_index(drop=True)

    features_df = building_features(
        df
    )

    return features_df


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():

    args = parse_args()

    print(
        f"\nTRAINING RANDOM FOREST FOR {args.ticker.upper()}"
    )

    # =============================================================================
    # DATA PRESENTATION
    # =============================================================================

    features_df = prepare_dataset(
        ticker=args.ticker
    )
    
    # =============================================================================
    # TRAIN TEST SPLIT
    # =============================================================================
    
    train_df, test_df = (
        time_series_train_test_split(
            features_df,
            train_size=TRAINING_SIZE
        )
    )

    # =============================================================================
    # FEATURES AND TARGET
    # ============================================================================

    X_train, y_train = (
        splitting_df_into_features_target(
            train_df
        )
    )

    X_test, y_test = (
        splitting_df_into_features_target(
            test_df
        )
    )

    # =============================================================================
    # TRAINING RANDOM FOREST MODEL
    # ============================================================================

    model = training_random_forest_model(
        X_train,
        y_train
    )

    # =============================================================================
    # PREDICTION AND EVALUATION
    # ============================================================================

    predictions = (
        prediction_with_random_forest_model(
            model,
            X_test
        )
    )

    # =============================================================================
    # EVALUATION
    # ============================================================================

    metrics = calculate_metrics(
        y_true=y_test,
        y_pred=predictions
    )

    print("\nRANDOM FOREST METRICS: ")
    print("-" * 30)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")
    print("-" * 30)

    # =============================================================================
    # SAVE MODEL AND METRICS
    # ============================================================================

    model_path = save_trained_model(
        model=model,
        model_name="random_forest",
        version=args.version,
        ticker=args.ticker
    )

    # =============================================================================
    # SAVE METRICS
    # =============================================================================

    save_model_metrics(
        metrics=metrics,
        ticker=args.ticker,
        model_name="random_forest",
        version=args.version
    )
    print(f"\nMODEL SAVED TO:\n{str(model_path).split('stock_forecast_project')[-1]}")


if __name__ == "__main__":
    main()