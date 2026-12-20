# STAGE 07 ===================== GENERATE FEATURE IMPORTANCE ======================== #

"""
OBJECTIVES
This script will perform the following workflow:
- Load historical stock data for the selected ticker.
- Select the rolling 10-year analysis period.
- Generate features using the existing feature engineering pipeline.
- Split the dataset chronologically into training and testing sets.
- Load the already-trained champion model.
- Calculate built-in feature importance.
- Calculate permutation feature importance using the test dataset.
- Compare both importance methods.
- Save the results to reports/explainability/.

This script will not retrain or optimize any model.
"""

"""
GENERATE FEATURE IMPORTANCE

This script performs:
1. Load historical stock data.
2. Select the 10-year analysis period.
3. Generate engineered features.
4. Prepare chronological train/test datasets.
5. Load the trained champion model.
6. Calculate built-in feature importance.
7. Calculate permutation feature importance.
8. Compare feature importance rankings.
9. Save feature importance reports.

Supported models:
- Random Forest
- XGBoost
- LightGBM
- CatBoost

From the terminal run: python scripts/generate_feature_importance.py --ticker MSFT --model random_forest --version v2 --period 10
--train_size 0.8 --n-repeats 5 --scoring neg_root_mean_squared_error --random-state 42 --n-jobs -1

python scripts/generate_feature_importance.py --ticker MSFT --model random_forest --version v2 --n-repeats 5 --random-state 42
"""

# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================

import argparse
from pathlib import Path
import pandas as pd

from stock_forecast_project.data_loader import (load_stock_data)
from stock_forecast_project.feature_eng_pipeline import (building_features)

from stock_forecast_project.model_utils import (
    splitting_df_into_features_target,
    time_series_train_test_split,
    load_trained_model
)

from stock_forecast_project.feature_importance import (
    get_builtin_feature_importance,
    get_permutation_feature_importance,
    compare_feature_importance
)


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORTS_DIR = (PROJECT_ROOT/"reports"/"explainability")

# =============================================================================
# DATASET PREPARATION
# =============================================================================

def prepare_dataset(
    ticker: str,
    period_selected: int,
    train_size: float
):
    """
    Prepare the evaluation dataset using the existing forecasting pipeline

    Returns
    -------
    X_test: pd.DataFrame
        Test features

    y_test: pd.Series
        Test target values
    """

    # LOAD HISTORICAL STOCK DATA

    df = load_stock_data(ticker=ticker)

    # ENSURE CHRONOLOGICAL ORDER

    df = (df.sort_values("date").reset_index(drop=True))

    # SELECT ANALYSIS PERIOD

    END_DATE = df["date"].max()

    START_DATE = (
        END_DATE - pd.DateOffset(years=period_selected)
    )

    df = (df.loc[df["date"] >= START_DATE]
        .copy()
        .reset_index(drop=True)
    )

    # GENERATE ENGINEERED FEATURES

    feature_df = building_features(df)

    # CHRONOLOGICAL TRAIN/TEST SPLIT

    train_df, test_df = (
        time_series_train_test_split(
            feature_df,
            train_size=train_size
        )
    )

    # EXTRACT TEST FEATURES AND TARGET

    X_test, y_test = (
        splitting_df_into_features_target(
            test_df
        )
    )

    return X_test, y_test


# =============================================================================
# GENERATE FEATURE IMPORTANCE
# =============================================================================

def generate_feature_importance(
    trained_model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int,
    scoring: str,
    random_state: int,
    n_jobs: int
):
    """
    Generate built-in importance,
    permutation importance and ranked comparison results.
    """

    # BUILT-IN FEATURE IMPORTANCE

    builtin_importance_df = (
        get_builtin_feature_importance(
            trained_model=trained_model,
            features_df=X_test
        )
    )

    # PERMUTATION FEATURE IMPORTANCE

    permutation_importance_df = (
        get_permutation_feature_importance(
            trained_model=trained_model,
            features_df=X_test,
            target=y_test,
            n_repeats=n_repeats,
            scoring=scoring,
            random_state=random_state,
            n_jobs=n_jobs,
        )
    )

    # COMPARE BOTH IMPORTANCE METHODS

    comparison_df = (
        compare_feature_importance(
            builtin_importance_df=builtin_importance_df,
            permutation_importance_df=permutation_importance_df
        )
    )

    return (builtin_importance_df, permutation_importance_df, comparison_df)


# =============================================================================
# SAVE FEATURE IMPORTANCE REPORTS
# =============================================================================

def save_feature_importance_reports(
    builtin_importance_df: pd.DataFrame,
    permutation_importance_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    ticker: str,
    model_name: str,
    version: str
):
    """
    SAVE FEATURE IMPORTANCE RESULTS TO THE REPORTS/EXPLAINABILITY DIRECTORY
    """

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    file_prefix = (
        f"{ticker}_{model_name}_{version}"
    )

    # DEFINE OUTPUT PATHS

    builtin_path = (REPORTS_DIR/f"{file_prefix}_builtin_importance.csv")

    permutation_path = (REPORTS_DIR/f"{file_prefix}_permutation_importance.csv")

    comparison_path = (REPORTS_DIR/f"{file_prefix}_importance_comparison.csv")

    # SAVE RESULTS

    builtin_importance_df.to_csv(
        builtin_path,
        index=False
    )

    permutation_importance_df.to_csv(
        permutation_path,
        index=False
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    return (
        builtin_path,
        permutation_path,
        comparison_path
    )


# =============================================================================
# COMMAND-LINE ARGUMENTS
# =============================================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=("GENERATE FEATURE IMPORTANCE REPORTS FOR A TRAINED STOCK FORECASTING MODEL")
    )

    # STOCK CONFIGURATION
    parser.add_argument(
        "--ticker",
        type=str,
        required=True,
        help="STOCK TICKER SYMBOL WITH EXAMPLE (MSFT, AAPL, TSLA, NVDA...)"
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=[
            "random_forest",
            "xgboost",
            "lightgbm",
            "catboost"
        ],
        help="TRAINED MODEL NAME",
    )

    parser.add_argument(
        "--version",
        type=str,
        required=True,
        help="SAVED MODEL VERSION"
    )

    # DATA CONFIGURATION
    parser.add_argument(
        "--period",
        type=int,
        default=10,
        help="HISTORICAL ANALYSIS PERIOD IN YEARS"
    )

    parser.add_argument(
        "--train-size",
        type=float,
        default=0.80,
        help="PROPORTION OF OBSERVATIONS USED FOR TRAINING"
    )

    # PERMUTATION CONFIGURATION
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=10,
        help="NUMBER OF PERMUTATION REPETITIONS"
    )

    parser.add_argument(
        "--scoring",
        type=str,
        default="neg_root_mean_squared_error",
        help="SCORING METRIC FOR PERMUTATION IMPORTANCE"
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="RANDOM SEED FOR REPRODUCIBILITY"
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="NUMBER OF PARALLEL WORKERS"
    )

    return parser.parse_args()


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():

    args = parse_arguments()

    # STANDARDIZE TICKER

    ticker = args.ticker.strip().upper()

    model_name = args.model

    version = args.version

    # VALIDATE CONFIGURATION

    if args.period < 1:
        raise ValueError("PERIOD MUST BE AT LEAST ONE YEAR")

    if not 0 < args.train_size < 1:
        raise ValueError("TRAIN SIZE MUST BE BETWEEN ZERO AND ONE")

    if args.n_repeats < 1:
        raise ValueError("N_REPEATS MUST BE POSITIVE")

    print("\nGENERATING FEATURE IMPORTANCE REPORTS: ")
    print("-" * 100)
    print(f"TICKER: {ticker}")
    print(f"MODEL: {model_name}")
    print(f"VERSION: {version}")

    # -------------------------------------------------------------------------
    # STEP 1: PREPARE EVALUATION DATASET
    # -------------------------------------------------------------------------

    X_test, y_test = prepare_dataset(
        ticker=ticker,
        period_selected=args.period,
        train_size=args.train_size,
    )

    print(f"\nTEST OBSERVATIONS: {len(X_test)}")

    print(f"NUMBER OF FEATURES: {X_test.shape[1]}")

    # -------------------------------------------------------------------------
    # STEP 2: LOAD TRAINED MODEL
    # -------------------------------------------------------------------------

    trained_model = load_trained_model(
        model_name=model_name,
        version=version,
        ticker=ticker,
    )

    print("\nTRAINED MODEL LOADED SUCCESSFULLY")

    # -------------------------------------------------------------------------
    # STEP 3: GENERATE FEATURE IMPORTANCE
    # -------------------------------------------------------------------------

    (
        builtin_importance_df,
        permutation_importance_df,
        comparison_df,
    ) = generate_feature_importance(
        trained_model=trained_model,
        X_test=X_test,
        y_test=y_test,
        n_repeats=args.n_repeats,
        scoring=args.scoring,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )

    # -------------------------------------------------------------------------
    # STEP 4: SAVE REPORTS
    # -------------------------------------------------------------------------

    (
        builtin_path,
        permutation_path,
        comparison_path,
    ) = save_feature_importance_reports(
        builtin_importance_df=builtin_importance_df,
        permutation_importance_df=permutation_importance_df,
        comparison_df=comparison_df,
        ticker=ticker,
        model_name=model_name,
        version=version,
    )

    # -------------------------------------------------------------------------
    # STEP 5: DISPLAY RESULTS
    # -------------------------------------------------------------------------

    print("\nTOP 10 FEATURES - BUILT-IN IMPORTANCE: ")

    print(builtin_importance_df.head(10).to_string(index=False))

    print("\nTOP 10 FEATURES - PERMUTATION IMPORTANCE: ")

    print(permutation_importance_df.head(10).to_string(index=False))

    print("\nFEATURE IMPORTANCE COMPARISON: ")

    print(comparison_df.head(10).to_string(index=False))

    print("\nREPORTS SAVED SUCCESSFULLY...")

    print(f"BUILT-IN IMPORTANCE: {str(builtin_path).split('stock_forecast_project')[-1]}")

    print(f"PERMUTATION IMPORTANCE: {str(permutation_path).split('stock_forecast_project')[-1]}")

    print(f"COMPARISON REPORT: {str(comparison_path).split('stock_forecast_project')[-1]}")
    print("-" * 100)


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()