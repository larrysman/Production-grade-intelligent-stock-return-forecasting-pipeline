# STAGE 3 - ENGINEERING FEATURES PIPELINE

"""
THE PIPELINE WILL:
- LOAD CACHED STOCK DATASET
- APPLY FEATURE ENGINEERING PIPELINE
- SAVE ENGINEERED FEATURES

USEFUL FOR GITHUB ACTIONS ON AUTOMATIC EXECUTION
"""

"""
BUILD FEATURES FROM RAW STOCK DATA.

Examples
--------
Build features:

    run on terminal: python scripts/engineer_features.py --ticker MSFT
"""

# IMPORT LIBRARIES AND DEPENDENCIES
from argparse import ArgumentParser
from pathlib import Path
import pandas as pd
from stock_forecast_project.data_loader import (load_stock_data)
from stock_forecast_project.feature_eng_pipeline import (building_features, building_features_v2)


# =============================================================================
# FOLDER PATHS
# =============================================================================

try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except NameError:
    PROJECT_ROOT = Path.cwd()

FEATURES_DIR = PROJECT_ROOT/"data"/"features"

FEATURES_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# COMMAND LINE INTERFACE - CLI
# =============================================================================

def parse_args():
    parser = ArgumentParser(
        description="ENGINEERING FORECASTING FEATURES"
    )

    parser.add_argument(
        "--ticker",
        type=str,
        required=True,
        help="STOCK TICKER SYMBOL EXAMPLE (MSFT, AAPL, NVDA, TSLA...)"
    )

    return parser.parse_args()


# SELECTED YEAR OF INTEREST
PERIOD_SELECTED = 10

# =============================================================================
# EXECUTABLE MAIN FUNCTIONS FOR FEATURE ENGINEERING
# =============================================================================

def main():
    
    args = parse_args()
    df = load_stock_data(
        ticker=args.ticker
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

    features_df = building_features(df)

    output_file = FEATURES_DIR/f"{args.ticker.upper()}_features.parquet"

    features_df.to_parquet(
        output_file,
        index=False
    )

    print("\nFEATURE ENGINEERING COMPLETED: ")
    print("-" * 30)
    print(f"TICKER: {args.ticker.upper()}")
    print(f"ROWS: {features_df.shape[0]}")
    print(f"COLUMNS: {features_df.shape[1]}")
    print(f"START_DATE: {features_df['date'].min().date()}")
    print(f"END_DATE: {features_df['date'].max().date()}")
    # print(f"SAVED TO: {output_file}")
    print(features_df.columns.tolist())
    print("-" * 30)


if __name__ == "__main__":
    main()