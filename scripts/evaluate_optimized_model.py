# ======================= EVALUATION OF THE OPTIMIZED HYPERPARAMETERS MODEL ==================== # 
"""
THIS SCRIPT SHOULD PERFORM:

Load Dataset
        ↓
Build Features
        ↓
Train/Test Split
        ↓
Load Original Champion
        ↓
Load Optimized Champion
        ↓
Generate Predictions
        ↓
Calculate Metrics
        ↓
Compare Results
        ↓
Save Comparison Report

EVALUATE OPTIMIZED MODEL

Examples
---------
run from the terminal: python scripts/evaluate_optimized_model.py --ticker MSFT --model random_forest --baseline-version v1 --optimized-version v2
"""

# IMPORT LIBRARIES AND DEPENDENCIES
import numpy as np
from argparse import ArgumentParser
from pathlib import Path
import pandas as pd
from stock_forecast_project.data_loader import (load_stock_data)
from stock_forecast_project.feature_eng_pipeline import (building_features)
from stock_forecast_project.model_utils import (
    splitting_df_into_features_target,
    time_series_train_test_split,
    load_trained_model,
    save_model_metrics
)
from stock_forecast_project.metrics import (calculate_metrics)


# PATHS TO FOLDERS
try:
    PROJECT_ROOT = (Path(__file__).resolve().parent.parent)
except NameError:
    PROJECT_ROOT = (Path.cwd())

# OPTIMIZED MODEL EVALUATION FOLDER
EVALUATION_DIR = (PROJECT_ROOT/"reports"/"optimization"/"optimized_evaluated")
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)


# CONSTANT VARIABLE
PERIOD_SELECTED = 10
# TRAINING SIZE
TRAINING_SIZE = 0.8

# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def parse_args():
    parser = ArgumentParser(
        description="COMPARE ORIGINAL AND OPTIMIZED MODEL"
    )
    parser.add_argument(
        "--ticker",
        required=True,
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=["random_forest", "xgboost", "lightgbm", "catboost"]
    )
    parser.add_argument(
        "--baseline-version",
        default="v1",
    )
    parser.add_argument(
        "--optimized-version",
        default="v2",
    )

    return parser.parse_args()


# =============================================================================
# DATASET PREPARATION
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

# ==========================================================
# SAVE COMPARISON REPORT
# ==========================================================
def save_comparison_report(
    comparison_df: pd.DataFrame,
    ticker: str,
    model_name: str
):
    output_file = (EVALUATION_DIR/(
        f"{ticker.upper()}_"
        f"{model_name}_"
        f"model_comparison.csv"
    )
    )

    comparison_df.to_csv(output_file, index=False)

    return output_file

# =================================================================
# SAVE CHAMPION SUMMARY
# =================================================================
def save_champion_summary(
    summary_df: pd.DataFrame,
    ticker: str,
    model_name: str,
):
    """
    SAVE CHAMPION SUMMARY
    """

    output_file = (EVALUATION_DIR/(
            f"{ticker.upper()}_"
            f"{model_name}_"
            f"champion_summary.csv"
        )
    )

    summary_df.to_csv(
        output_file,
        index=False,
    )

    return output_file


# =================================================================
# MAIN FUNCTION
# =================================================================

def main():

    args = parse_args()
    print(f"\nEVALUATING: {args.model.upper()}")

    # PREPARE DATASET
    feature_df = prepare_dataset(ticker=args.ticker)

    train_df, test_df = (
        time_series_train_test_split(
            feature_df,
            train_size=TRAINING_SIZE
        )
    )

    # FEATURE AND TARGET SPLIT
    X_test, y_test = (splitting_df_into_features_target(test_df))

    # LOAD BASELINE MODEL
    baseline_model = (
        load_trained_model(
            model_name=args.model,
            version=args.baseline_version,
            ticker=args.ticker
        )
    )

    # LOAD OPTIMIZED MODEL
    optimized_model = (
        load_trained_model(
            model_name=args.model,
            version=args.optimized_version,
            ticker=args.ticker
        )
    )

    # BASELINE PREDICTIONS
    baseline_predictions = (
        baseline_model.predict(
            X_test
        )
    )

    # OPTIMIZED PREDICTIONS
    optimized_predictions = (
        optimized_model.predict(
            X_test
        )
    )
  
    # CALCULATE BASELINE METRICS
    baseline_metrics = (
        calculate_metrics(
            y_true=y_test,
            y_pred=baseline_predictions,
        )
    )

    # CALCULATE OPTIMIZED METRICS
    optimized_metrics = (
        calculate_metrics(
            y_true=y_test,
            y_pred=optimized_predictions,
        )
    )

    # SAVE BASELINE METRICS
    save_model_metrics(
        metrics=baseline_metrics,
        ticker=args.ticker,
        model_name=
        f"{args.model}_baseline",
        version=args.baseline_version
    )

    # SAVE OPTIMIZED METRICS
    save_model_metrics(
        metrics=optimized_metrics,
        ticker=args.ticker,
        model_name=
        f"{args.model}_optimized",
        version=args.optimized_version
    )

    # SAVE COMPARISON REPORT
    # =============================================================================
    # COMPARISON DATAFRAME
    # =============================================================================

    comparison_df = pd.DataFrame(
    [
    {
        "ticker": (args.ticker.upper()),
        "model": (args.model),
        "version": (args.baseline_version),
        **baseline_metrics,
    },

    {
        "ticker": (args.ticker.upper()),
        "model": (args.model),
        "version": (args.optimized_version),
        **optimized_metrics,
    },
    ]
    )

    # =============================================================================
    # RMSE IMPROVEMENT CALCULATION
    # =============================================================================
    original_rmse = (baseline_metrics["rmse"])
    optimized_rmse = (optimized_metrics["rmse"])
    rmse_improvement = (original_rmse - optimized_rmse)
    if original_rmse > 0:
        rmse_improvement_pct = (rmse_improvement/original_rmse) * 100
    else:
        rmse_improvement_pct = np.nan
    
    
    # =============================================================================
    # CHAMPION DECISION
    # =============================================================================

    if optimized_rmse < original_rmse:
        winner = (args.optimized_version)
    else:
        winner = (args.baseline_version)
    
    
    # =============================================================================
    # CHAMPION SUMMARY
    # =============================================================================

    summary_df = pd.DataFrame([
            {
                "ticker": (args.ticker.upper()),
                "model": (args.model),
                "winner": (winner),
                "baseline_version": (args.baseline_version),
                "optimized_version": (args.optimized_version),
                "original_rmse": (original_rmse),
                "optimized_rmse": (optimized_rmse),
                "rmse_improvement": (rmse_improvement),
                "rmse_improvement_pct": (rmse_improvement_pct),
            }
        ]
    )
     
    # =============================================================================
    # SAVE REPORTS
    # =============================================================================

    comparison_path = (
        save_comparison_report(
            comparison_df=comparison_df,
            ticker=args.ticker,
            model_name=args.model,
        )
    )

    summary_path = (
        save_champion_summary(
            summary_df=summary_df,
            ticker=args.ticker,
            model_name=args.model,
        )
    )

    # =============================================================================
    # DISPLAY RESULTS
    # =============================================================================

    print("\nMODEL COMPARISON: ")
    print(comparison_df)
    print("\nCHAMPION SUMMARY: ")
    print(summary_df)
    print(summary_df.columns.tolist())
    print(f"\nWINNER: {winner}")
    print(
        f"\nRMSE IMPROVEMENT: "
        f"{rmse_improvement_pct:.2f}%"
    )
    print(
        f"\nCOMPARISON REPORT:\n"
        f"{str(comparison_path).split('stock_forecast_project')[-1]}"
    )
    print(
        f"\nSUMMARY REPORT:\n"
        f"{str(summary_path).split('stock_forecast_project')[-1]}"
    )


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()