# OPTIMIZING THE CHAMPION MODEL ORCHESTRATION PIPELINE

"""
OPTIMIZE THE CHAMPION MODEL FOR BETTER PERFORMANCE

Examples
--------
run from the terminal: python scripts/optimize_model.py --ticker META --model xgboost --version v2
"""

# IMPORT LIBRARIES AND DEPENDENCIES
from argparse import ArgumentParser
from pathlib import Path
import json
import pandas as pd

from stock_forecast_project.data_loader import (load_stock_data)
from stock_forecast_project.feature_eng_pipeline import (building_features)
from stock_forecast_project.model_utils import (
    splitting_df_into_features_target,
    time_series_train_test_split,
    save_trained_model,
)
from stock_forecast_project.optimizer_pipeline import (
    optimize_model,
    get_best_estimator,
    get_best_parameters,
    get_best_score,
    get_search_results
)
from stock_forecast_project.optimization_config import (RANDOM_SEARCH_CONFIG)


# CONSTANT VARIABLE
PERIOD_SELECTED = 10


# =============================================================================
# PROJECT PATHS
# =============================================================================
try:
    PROJECT_ROOT = (Path(__file__).resolve().parent.parent)
except NameError:
    PROJECT_ROOT = (Path.cwd())

# EACH DIRECTORY

REPORTS_DIR = (PROJECT_ROOT/"reports")

# REPORTS_DIR.mkdir(parents=True, exist_ok=True)

OPTIMIZATION_RESULTS_DIR = (REPORTS_DIR/"optimization")

OPTIMIZATION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# TRAINING SIZE
TRAINING_SIZE = 0.8

# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def parse_args():

    parser = ArgumentParser(
        description="OPTIMIZE CHAMPION MODEL"
    )

    parser.add_argument(
        "--ticker",
        type=str,
        required=True,
        help="STOCK TICKER SYMBOL EXAMPLE (MSFT, TSLA, NVDA, META, GOOGL...)"
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=[
            "random_forest",
            "xgboost",
            "lightgbm",
            "catboost",
        ],
        help="MODEL TO OPTIMIZE"
    )

    parser.add_argument(
        "--version",
        type=str,
        default="v1",
        help="OPTIMIZE MODEL VERSION"
    )

    return parser.parse_args()



# DATA PREPARATION
# =============================================================================
# PREPARE DATASET
# =============================================================================

def prepare_dataset(
    ticker: str,
):

    df = load_stock_data(
        ticker=ticker,
    )

    END_DATE = (
        df["date"]
        .max()
    )

    START_DATE = (
        END_DATE
        - pd.DateOffset(
            years=PERIOD_SELECTED
        )
    )

    df = (
        df.loc[
            df["date"] >= START_DATE
        ]
        .copy()
        .reset_index(drop=True)
    )

    feature_df = (
        building_features(
            df
        )
    )

    return feature_df

# =============================================================================
# SAVE BEST PARAMETERS
# =============================================================================

def save_best_parameters(
    best_parameters: dict,
    ticker: str,
    model_name: str,
    version: str,
):

    output_file = (
        OPTIMIZATION_RESULTS_DIR
        /(
            f"{ticker.upper()}_"
            f"{model_name}_"
            f"{version}_"
            f"best_parameters.json"
        )
    )

    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(best_parameters, file, indent=4)

    return output_file


# =============================================================================
# SAVE OPTIMIZATION SUMMARY
# =============================================================================

def save_optimization_results(
    ticker: str,
    model_name: str,
    version: str,
    best_score: float,
):

    results_df = pd.DataFrame(
        [
            {
                "ticker": ticker.upper(),

                "model": model_name,

                "version": version,

                "best_cv_score": best_score,
            }
        ]
    )

    output_file = (
        OPTIMIZATION_RESULTS_DIR
        / (
            f"{ticker.upper()}_"
            f"{model_name}_"
            f"{version}_"
            f"optimized_results.csv"
        )
    )

    results_df.to_csv(
        output_file,
        index=False,
    )

    return output_file


# =============================================================================
# SAVE SEARCH RESULTS
# =============================================================================

def save_search_results(
    search_results_df: pd.DataFrame,
    ticker: str,
    model_name: str,
    version: str,
):
    """
    SAVE COMPLETE OPTIMIZATION SEARCH RESULTS

    Parameters
    ----------
    search_results_df: pd.DataFrame

    ticker: str

    model_name: str

    version: str

    Returns
    -------
    Path
        Path to saved search results.
    """

    output_file = (
        OPTIMIZATION_RESULTS_DIR
        / (
            f"{ticker.upper()}_"
            f"{model_name}_"
            f"{version}_"
            f"search_results.csv"
        )
    )

    search_results_df.to_csv(
        output_file,
        index=False,
    )

    return output_file


# =============================================================================
# MAIN FUNCTION FOR ORCHESTRATION
# =============================================================================

def main():

    args = parse_args()

    print(
        f"\nOPTIMIZING... "
        f"{args.model.upper()} "
        f"FOR "
        f"{args.ticker.upper()}"
    )

    # -------------------------------------------------------------------------
    # DATA
    # -------------------------------------------------------------------------

    feature_df = prepare_dataset(
        ticker=args.ticker
    )

    train_df, test_df = (
        time_series_train_test_split(
            feature_df,
            train_size=TRAINING_SIZE,
        )
    )

    X_train, y_train = (
        splitting_df_into_features_target(
            train_df
        )
    )

    # -------------------------------------------------------------------------
    # OPTIMIZATION
    # -------------------------------------------------------------------------

    optimizer = (
            optimize_model(
                model_name=args.model,
                X_train=X_train,
                y_train=y_train,
                optimization_config=RANDOM_SEARCH_CONFIG
            )
        )

    # optimizer = (
    #     optimize_model(
    #         model_name=args.model,
    #         X_train=X_train,
    #         y_train=y_train,
    #     )
    # )

    best_estimator = (
        get_best_estimator(
            optimizer
        )
    )

    best_parameters = (
        get_best_parameters(
            optimizer
        )
    )

    best_score = (
        get_best_score(
            optimizer
        )
    )

    search_results_df = (
        get_search_results(
            optimizer
        )
    )
    
    # -------------------------------------------------------------------------
    # SAVE MODEL
    # -------------------------------------------------------------------------

    model_path = save_trained_model(
        model=best_estimator,
        model_name=args.model,
        version=args.version,
        ticker=args.ticker
    )

    # -------------------------------------------------------------------------
    # SAVE PARAMETERS
    # -------------------------------------------------------------------------

    parameter_path = (
        save_best_parameters(
            best_parameters=best_parameters,
            ticker=args.ticker,
            model_name=args.model,
            version=args.version,
        )
    )

    # -------------------------------------------------------------------------
    # SAVE RESULTS
    # -------------------------------------------------------------------------

    results_path = (
        save_optimization_results(
            ticker=args.ticker,
            model_name=args.model,
            version=args.version,
            best_score=best_score,
        )
    )

    search_results_path = (
        save_search_results(
            search_results_df=search_results_df,
            ticker=args.ticker,
            model_name=args.model,
            version=args.version,
        )
    )

    print("\nOPTIMIZATION COMPLETED: ")

    print("-" * 30)
    print(f"\nBEST_SCORE: "
        f"{best_score:.6f}"
    )

    print("\nBEST_PARAMETERS: ")
    for key, value in best_parameters.items():
        print(f"{key}: {value}")
    print("-" * 30)

    print(
        f"\nOPTIMIZED_MODEL:\n"
        f"{str(model_path).split('stock_forecast_project')[-1]}"
    )

    print(
        f"\nPARAMETERS: \n"
        f"{str(parameter_path).split('stock_forecast_project')[-1]}"
    )

    print(
        f"\nRESULTS: \n"
        f"{str(results_path).split('stock_forecast_project')[-1]}"
    )

    print(
        f"\nSEARCH RESULTS: \n"
        f"{str(search_results_path).split('stock_forecast_project')[-1]}"
    )


if __name__ == "__main__":
    main()