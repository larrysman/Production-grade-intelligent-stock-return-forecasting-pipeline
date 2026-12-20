# STAGE 1.2 - SCRIPTS - DOWNLOAD DATA PIPELINE
"""
THIS SCRIPT IS A THIN COMMAND-LINE WRAPPER AROUND THE `load_stock_data()` AND IT IS RESPONSIBLE FOR:
- Download data for a specified stock ticker
- Use the caching mechanism already implemented
- Optionally force a refresh
- Executable locally
- Executable from GitHub Actions
"""

"""
DOWNLOAD STOCK DATA FROM YAHOO FINANCE.

Examples
--------
TO DOWNLOAD DATA USING CACHE:

    python scripts/download_data.py --ticker MSFT

TO FORCE FRESH DOWNLOAD:

    python scripts/download_data.py --ticker MSFT --refresh
"""

# IMPORT DEPENDENCIES, MODULE AND LIBARIES
from argparse import ArgumentParser
from stock_forecast_project.data_loader import load_stock_data

# ========== CLI PARSE FUNCTION ====================
def parse_args():
    """
    PARSE COMMAND-LINE ARGUMENTS
    """
    parser = ArgumentParser(
        description="DOWNLOAD STOCK DATA FROM YAHOO FINANCE WEBSITE..."
    )

    parser.add_argument(
        "--ticker",
        type=str,
        required=True,
        help="STOCK TICKER SYMBOL EXAMPLE (MSFT, AAPL, NVDA, TSLA...)",
    )

    parser.add_argument(
        "--refresh",
        action="store_true",
        help="FORCE FRESH DOWNLOAD AND OVERWRITE CACHE.",
    )

    return parser.parse_args()


## ================== EXECUTABLE MAIN FUNCTION ================== ##
def main():
    """
    MAIN EXECUTION ENTRY POINT
    """
    args = parse_args()

    df = load_stock_data(
        ticker=args.ticker,
        refresh=args.refresh,
    )

    print("\nDOWNLOAD COMPLETED: ")
    print("=" * 30)
    print(f"TICKER      : {args.ticker.upper()}")
    print(f"ROWS        : {len(df):,}")
    print(f"COLUMNS     : {df.shape[1]}")
    print(f"START_DATE  : {df['date'].min().date()}")
    print(f"END_DATE    : {df['date'].max().date()}")
    print("=" * 30)


if __name__ == "__main__":
    main()