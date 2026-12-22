# STAGE 8.3 ================== GENERATE STOCK RETURN FORECASTS ========================= #

"""
GENERATE STOCK RETURN FORECAST

This script performs:
- Configure forecasting parameters.
- Execute the stock return forecasting pipeline.
- Retrieve the next-day-return forecast.
- Display the forecast and its direction.
- Save forecasting results as CSV and JSON.

Supported Models:
- Random Forest
- XGBoost
- LightGBM
- CatBoost

Run from terminal:
python scripts/generate_forecast.py --ticker MSFT --model random_forest --version v2
python scripts/generate_forecast.py --ticker MSFT --model random_forest --version v2 --period 10

"""

# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================
import argparse
import json
from pathlib import Path
import pandas as pd

from stock_forecast_project.forecast_pipeline import (run_forecast_pipeline)


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORTS_DIR = (PROJECT_ROOT/"reports"/"forecasts")


# =============================================================================
# SAVE FORECAST REPORTS
# =============================================================================
def save_forecast_reports(
    forecast_result: dict,
):
    """
    Save the generated stock return forecast

    Outputs
    -------
    CSV report
    JSON report

    Returns
    -------
    tuple
        Paths to the saved reports.
    """

    # CREATE REPORT DIRECTORY
    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # EXTRACT FORECAST METADATA
    ticker = forecast_result["ticker"]
    model_name = forecast_result["model"]
    version = forecast_result["version"]
    observation_date = forecast_result["observation_date"]

    # DEFINE FILE PREFIX
    file_prefix = (f"{ticker}_{model_name}_{version}_{observation_date}")

    # -------------------------------------------------------------------------
    # DEFINE REPORT PATHS
    # -------------------------------------------------------------------------
    csv_path = (REPORTS_DIR/f"{file_prefix}_forecast.csv")

    json_path = (REPORTS_DIR/f"{file_prefix}_forecast.json")

    # -------------------------------------------------------------------------
    # SAVE CSV REPORT
    # -------------------------------------------------------------------------
    forecast_df = pd.DataFrame([forecast_result])

    forecast_df.to_csv(
        csv_path,
        index=False,
    )

    # -------------------------------------------------------------------------
    # SAVE JSON REPORT
    # -------------------------------------------------------------------------
    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            forecast_result,
            file,
            indent=4,
            allow_nan=False,
        )

    return (
        csv_path,
        json_path,
    )


# =============================================================================
# COMMAND-LINE ARGUMENTS
# =============================================================================
def parse_arguments():
    """
    Define and parse command-line forecasting parameters runnable on the terminal
    """

    parser = argparse.ArgumentParser(
        description="GENERATE NEXT-DAY STOCK RETURN FORECASTS USING AN EXISTING TRAINED MODEL"
    )

    # -------------------------------------------------------------------------
    # STOCK CONFIGURATION
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--ticker",
        type=str,
        required=True,
        help="Stock ticker symbol",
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
        help="Trained forecasting model",
    )

    parser.add_argument(
        "--version",
        type=str,
        required=True,
        help="Saved model version",
    )

    # -------------------------------------------------------------------------
    # FORECAST CONFIGURATION
    # -------------------------------------------------------------------------

    parser.add_argument(
        "--period",
        type=int,
        default=10,
        help="Historical analysis period in years.",
    )

    return parser.parse_args()


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():

    # -------------------------------------------------------------------------
    # STEP 1: PARSE COMMAND-LINE ARGUMENTS
    # -------------------------------------------------------------------------
    args = parse_arguments()

    ticker = args.ticker.strip().upper()

    model_name = args.model

    version = args.version.strip()

    period_selected = args.period

    # -------------------------------------------------------------------------
    # STEP 2: VALIDATE CONFIGURATION
    # -------------------------------------------------------------------------
    if not ticker:
        raise ValueError(
            "TICKER CANNOT BE EMPTY"
        )

    if not version:
        raise ValueError(
            "MODEL VERSION CANNOT BE EMPTY"
        )

    if period_selected < 1:
        raise ValueError(
            "PERIOD MUST BE AT LEAST ONE YEAR"
        )

    print("\nGENERATING STOCK RETURN FORECAST: ")

    print("-" * 100)
    print(f"TICKER: {ticker}")
    print(f"MODEL: {model_name}")
    print(f"VERSION: {version}")
    print(f"HISTORICAL PERIOD: {period_selected} YEARS")

    # -------------------------------------------------------------------------
    # STEP 3: EXECUTE FORECASTING PIPELINE
    # -------------------------------------------------------------------------
    forecast_result = run_forecast_pipeline(
        ticker=ticker,
        model_name=model_name,
        version=version,
        period_selected=period_selected,
    )

    # -------------------------------------------------------------------------
    # STEP 4: EXTRACT FORECAST RESULTS
    # -------------------------------------------------------------------------
    observation_date = (forecast_result["observation_date"])

    predicted_return = (forecast_result["predicted_return"])

    predicted_return_pct = (forecast_result["predicted_return_pct"])

    forecast_direction = (forecast_result["forecast_direction"])

    number_of_features = (forecast_result["number_of_features"])

    # -------------------------------------------------------------------------
    # STEP 5: DISPLAY FORECAST RESULTS
    # -------------------------------------------------------------------------
    print("\nSTOCK RETURN FORECAST RESULTS: ")

    print("-" * 100)
    print(
        f"OBSERVATION DATE: {observation_date}"
    )
    print(
        f"FORECAST HORIZON: "
        f"{forecast_result['forecast_horizon']}"
    )
    print(f"NUMBER OF FEATURES: {number_of_features}")
    print(f"PREDICTED NEXT DAY STOCK RETURN: {predicted_return:.6f}")
    print(
        f"PREDICTED RETURN (%): "
        f"{predicted_return_pct:.3f}%"
    )
    print(f"FORECAST DIRECTION: {forecast_direction}")

    # -------------------------------------------------------------------------
    # STEP 6: SAVE FORECAST REPORTS
    # -------------------------------------------------------------------------
    (csv_path, json_path) = save_forecast_reports(forecast_result=forecast_result)

    # -------------------------------------------------------------------------
    # STEP 7: DISPLAY REPORT PATHS
    # -------------------------------------------------------------------------
    print("\nFORECAST GENERATED SUCCESSFULLY...")
    print("\nSAVED FORECAST REPORTS: ")
    print(f"CSV REPORT: {str(csv_path).split('stock_forecast_project')[-1]}")
    print(f"JSON REPORT: {str(json_path).split('stock_forecast_project')[-1]}")
    print("-" * 100)

# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    main()