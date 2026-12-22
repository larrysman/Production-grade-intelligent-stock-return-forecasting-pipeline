# STAGE 9.4 ================== BACKTESTING EXECUTION SCRIPT ================================ #

"""
RUN BACKTESTING PIPELINE

This script performs:
- Configure historical backtesting parameters.
- Execute the backtesting pipeline.
- Retrieve historical out-of-sample predictions.
- Retrieve detailed backtesting results.
- Retrieve financial performance metrics.
- Retrieve forecasting diagnostics.
- Save evaluation reports and metadata.

Supported models:
- Random Forest
- XGBoost
- LightGBM
- CatBoost

The primary objective is financial forecasting evaluation.
Hypothetical trading performance is used as a secondary measure of economic usefulness

To run from the terminal:
python scripts/run_backtest.py --ticker MSFT --model random_forest --version v2
"""

# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================
import argparse
import json

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from stock_forecast_project.backtest_pipeline import (run_backtest_pipeline)


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORTS_DIR = (PROJECT_ROOT/"reports"/"backtesting")

# =============================================================================
# CONVERT NUMPY AND PANDAS VALUES FOR JSON SERIALIZATION
# =============================================================================

def prepare_json_data(
    data,
):
    """
    Convert NumPy and pandas values into JSON-compatible Python values.

    Undefined numerical values are represented as null in JSON.
    """

    if isinstance(data, dict):

        return {
            key: prepare_json_data(value)
            for key, value in data.items()
        }

    if isinstance(data, (list, tuple)):
        return [prepare_json_data(value) for value in data]

    if isinstance(data, (np.integer,)):
        return int(data)

    if isinstance(data, (np.floating,)):
        data = float(data)

    if isinstance(data, float):
        if not np.isfinite(data):
            return None

        return data

    if isinstance(data, (pd.Timestamp, datetime)):
        return data.isoformat()

    if data is None:
        return None

    return data


# =============================================================================
# SAVE BACKTESTING REPORTS
# =============================================================================

def save_backtest_reports(
    backtest_results: dict,
):
    """
    Save the five backtesting reports.

    Reports
    -------
    1. Historical predictions CSV.
    2. Detailed backtesting CSV.
    3. Financial performance CSV.
    4. Forecasting diagnostics JSON.
    5. Evaluation metadata JSON.

    Returns
    -------
    dict
        File paths for the saved reports.
    """

    # -------------------------------------------------------------------------
    # CREATE REPORT DIRECTORY
    # -------------------------------------------------------------------------

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # EXTRACT RESULTS
    # -------------------------------------------------------------------------

    predictions_df = backtest_results[
        "predictions"
    ]

    backtest_df = backtest_results[
        "backtest"
    ]

    performance_df = backtest_results[
        "performance"
    ]

    diagnostics = backtest_results[
        "diagnostics"
    ]

    metadata = backtest_results[
        "metadata"
    ].copy()

    # -------------------------------------------------------------------------
    # DEFINE FILE PREFIX
    # -------------------------------------------------------------------------

    ticker = metadata["ticker"]

    model_name = metadata["model"]

    version = metadata["version"]

    first_date = metadata["first_backtest_date"]

    last_date = metadata["last_backtest_date"]

    # UNIQUE EXECUTION IDENTIFIER

    generated_at = datetime.now(timezone.utc)

    run_timestamp = generated_at.strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    file_prefix = (
        f"{ticker}_{model_name}_{version}_"
        f"{first_date}_{last_date}_{run_timestamp}"
    )

    # RECORD EXECUTION METADATA
    metadata["generated_at_utc"] = (
        generated_at.isoformat()
    )

    metadata["run_id"] = run_timestamp

    # -------------------------------------------------------------------------
    # DEFINE REPORT PATHS
    # -------------------------------------------------------------------------

    predictions_path = (
        REPORTS_DIR
        / f"{file_prefix}_predictions.csv"
    )

    backtest_path = (
        REPORTS_DIR
        / f"{file_prefix}_backtest_results.csv"
    )

    performance_path = (
        REPORTS_DIR
        / f"{file_prefix}_performance.csv"
    )

    diagnostics_path = (
        REPORTS_DIR
        / f"{file_prefix}_diagnostics.json"
    )

    metadata_path = (
        REPORTS_DIR
        / f"{file_prefix}_metadata.json"
    )

    # -------------------------------------------------------------------------
    # SAVE HISTORICAL PREDICTIONS
    # -------------------------------------------------------------------------
    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    # -------------------------------------------------------------------------
    # SAVE DETAILED BACKTESTING RESULTS
    # -------------------------------------------------------------------------
    backtest_df.to_csv(
        backtest_path,
        index=False,
    )

    # -------------------------------------------------------------------------
    # SAVE FINANCIAL PERFORMANCE
    # -------------------------------------------------------------------------
    performance_df.to_csv(
        performance_path,
        index=True,
    )

    # -------------------------------------------------------------------------
    # SAVE FORECASTING DIAGNOSTICS
    # -------------------------------------------------------------------------
    with open(
        diagnostics_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            prepare_json_data(diagnostics),
            file,
            indent=4,
            allow_nan=False,
        )

    # -------------------------------------------------------------------------
    # SAVE EVALUATION METADATA
    # -------------------------------------------------------------------------
    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            prepare_json_data(metadata),
            file,
            indent=4,
            allow_nan=False,
        )

    # -------------------------------------------------------------------------
    # RETURN REPORT PATHS
    # -------------------------------------------------------------------------
    return {
        "predictions": predictions_path,
        "backtest": backtest_path,
        "performance": performance_path,
        "diagnostics": diagnostics_path,
        "metadata": metadata_path,
    }


# =============================================================================
# COMMAND-LINE ARGUMENTS
# =============================================================================
def parse_arguments():
    """
    Configure the backtesting pipeline
    through command-line arguments.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate historical stock return forecasts and hypothetical financial performance"
        )
    )

    # -------------------------------------------------------------------------
    # STOCK AND MODEL CONFIGURATION
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--ticker",
        type=str,
        required=True,
        help="Stock ticker symbol example (MSFT, AAPL, GOOGL, TSLA...)",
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
        help="Trained model name",
    )

    parser.add_argument(
        "--version",
        type=str,
        required=True,
        help="Saved model version.",
    )

    # -------------------------------------------------------------------------
    # HISTORICAL DATA CONFIGURATION
    # -------------------------------------------------------------------------

    parser.add_argument(
        "--period",
        type=int,
        default=10,
        help="Historical analysis period in years",
    )

    parser.add_argument(
        "--initial-train-size",
        type=float,
        default=0.80,
        help="Initial chronological training proportion",
    )

    # -------------------------------------------------------------------------
    # MODEL REFITTING CONFIGURATION
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--retrain-every",
        type=int,
        default=20,
        help="Number of prediction observations between model refits.",
    )

    # -------------------------------------------------------------------------
    # FINANCIAL EVALUATION CONFIGURATION
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--transaction-cost",
        type=float,
        default=0.001,
        help="Proportional transaction cost per unit of turnover",
    )

    parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=0.0,
        help="Annualized risk-free rate expressed as a decimal",
    )

    parser.add_argument(
        "--periods-per-year",
        type=int,
        default=252,
        help="Number of trading periods per year",
    )

    return parser.parse_args()


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():

    # -------------------------------------------------------------------------
    # STEP 1: PARSE ARGUMENTS
    # -------------------------------------------------------------------------

    args = parse_arguments()

    ticker = args.ticker.strip().upper()

    model_name = args.model

    version = args.version.strip()

    # -------------------------------------------------------------------------
    # STEP 2: VALIDATE CONFIGURATION
    # -------------------------------------------------------------------------

    if not ticker:
        raise ValueError(
            "TICKER CANNOT BE EMPTY."
        )

    if not version:
        raise ValueError(
            "MODEL VERSION CANNOT BE EMPTY."
        )

    if args.period < 1:
        raise ValueError(
            "PERIOD MUST BE AT LEAST ONE YEAR."
        )

    if not 0 < args.initial_train_size < 1:
        raise ValueError(
            "INITIAL TRAIN SIZE MUST BE BETWEEN ZERO AND ONE."
        )

    if args.retrain_every < 1:
        raise ValueError(
            "RETRAIN_EVERY MUST BE POSITIVE."
        )

    if not np.isfinite(args.transaction_cost):
        raise ValueError(
            "TRANSACTION COST MUST BE FINITE."
        )

    if not 0 <= args.transaction_cost < 1:
        raise ValueError(
            "TRANSACTION COST MUST BE BETWEEN ZERO AND ONE."
        )

    if not np.isfinite(args.risk_free_rate):
        raise ValueError(
            "RISK-FREE RATE MUST BE FINITE."
        )

    if args.risk_free_rate <= -1:
        raise ValueError(
            "RISK-FREE RATE MUST BE GREATER THAN -100%."
        )

    if args.periods_per_year < 1:
        raise ValueError(
            "PERIODS_PER_YEAR MUST BE POSITIVE."
        )

    # -------------------------------------------------------------------------
    # STEP 3: DISPLAY CONFIGURATION
    # -------------------------------------------------------------------------
    print(
        "\nRUNNING HISTORICAL BACKTEST: "
    )

    print("-" * 100)

    print(f"TICKER: {ticker}")

    print(f"MODEL: {model_name}")

    print(f"VERSION: {version}")

    print(
        f"HISTORICAL PERIOD: {args.period} YEARS"
    )

    print(
        f"INITIAL TRAIN SIZE: {args.initial_train_size:.0%}"
    )

    print(
        f"RETRAIN EVERY: {args.retrain_every} OBSERVATIONS"
    )

    print(
        f"TRANSACTION COST: {args.transaction_cost:.2%}"
    )

    print(
        f"ANNUAL RISK-FREE RATE: {args.risk_free_rate:.2%}"
    )

    # -------------------------------------------------------------------------
    # STEP 4: EXECUTE BACKTESTING PIPELINE
    # -------------------------------------------------------------------------

    backtest_results = run_backtest_pipeline(
        ticker=ticker,
        model_name=model_name,
        version=version,
        period_selected=args.period,
        initial_train_size=args.initial_train_size,
        retrain_every=args.retrain_every,
        transaction_cost=args.transaction_cost,
        risk_free_rate=args.risk_free_rate,
        periods_per_year=args.periods_per_year,
    )

    # -------------------------------------------------------------------------
    # STEP 5: EXTRACT RESULTS
    # -------------------------------------------------------------------------

    predictions_df = backtest_results[
        "predictions"
    ]

    performance_df = backtest_results[
        "performance"
    ]

    diagnostics = backtest_results[
        "diagnostics"
    ]

    metadata = backtest_results[
        "metadata"
    ]

    # -------------------------------------------------------------------------
    # STEP 6: DISPLAY FORECASTING SUMMARY
    # -------------------------------------------------------------------------

    print(
        "\nFORECASTING EVALUATION: "
    )

    print("-" * 100)

    print(
        f"BACKTEST START: {metadata['first_backtest_date']}"
    )

    print(
        f"BACKTEST END: {metadata['last_backtest_date']}"
    )

    print(
        f"NUMBER OF PREDICTIONS: {len(predictions_df)}"
    )

    print(
        f"DIRECTIONAL ACCURACY: "
        f"{diagnostics['directional_accuracy']:.2%}"
    )

    # -------------------------------------------------------------------------
    # STEP 7: DISPLAY FINANCIAL PERFORMANCE
    # -------------------------------------------------------------------------
    print(
        "\nFINANCIAL PERFORMANCE COMPARISON:"
    )

    print("-" * 100)

    print(
        performance_df.to_string()
    )

    # -------------------------------------------------------------------------
    # STEP 8: DISPLAY STRATEGY DIAGNOSTICS
    # -------------------------------------------------------------------------

    print(
        "\nSTRATEGY DIAGNOSTICS: "
    )

    print("-" * 100)

    print(
        f"MARKET EXPOSURE: "
        f"{diagnostics['market_exposure']:.2%}"
    )

    print(
        f"TOTAL POSITION TURNOVER: "
        f"{diagnostics['total_turnover']:.0f}"
    )

    # -------------------------------------------------------------------------
    # STEP 9: SAVE REPORTS
    # -------------------------------------------------------------------------

    report_paths = save_backtest_reports(
        backtest_results=backtest_results,
    )

    # -------------------------------------------------------------------------
    # STEP 10: DISPLAY SAVED REPORTS
    # -------------------------------------------------------------------------

    print(
        "\nBACKTESTING COMPLETED SUCCESSFULLY."
    )

    print("-" * 100)

    print("\nSAVED REPORTS: ")

    print(
        f"HISTORICAL PREDICTIONS: "
        f"stock_forecast_project{str(report_paths['predictions']).split('stock_forecast_project')[-1]}"
    )

    print(
        f"BACKTEST RESULTS: "
        f"stock_forecast_project{str(report_paths['backtest']).split('stock_forecast_project')[-1]}"
    )

    print(
        f"FINANCIAL PERFORMANCE: "
        f"stock_forecast_project{str(report_paths['performance']).split('stock_forecast_project')[-1]}"
    )

    print(
        f"FORECASTING DIAGNOSTICS: "
        f"stock_forecast_project{str(report_paths['diagnostics']).split('stock_forecast_project')[-1]}"
    )

    print(
        f"EVALUATION METADATA: "
        f"stock_forecast_project{str(report_paths['metadata']).split('stock_forecast_project')[-1]}"
    )


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()