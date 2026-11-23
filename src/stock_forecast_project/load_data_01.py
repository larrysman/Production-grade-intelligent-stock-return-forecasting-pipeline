### -- STAGE 01 - LOADING DATA DIRECTLY FROM THE YAHOO FINANCE WEBSITE -- ##
"""
MODULE TO LOAD THE DATA FROM THE YAHOO FINANCE WEBSITE AND CACHED.
"""

### IMPORT RELEVANT LIBRARIES
from datetime import datetime
from pathlib import Path
import pandas as pd
import yfinance as yf
import pyarrow

### PATH TO THE FOLDERS
# try:
#     PROJECT_ROOT = Path(__file__).resolve().parent.parent
# except NameError:
#     PROJECT_ROOT = Path.cwd()

# CACHE_DIR = PROJECT_ROOT/"data"/"cache"
# CACHE_DIR.mkdir(parents=True, exist_ok=True)

try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
except NameError:
    PROJECT_ROOT = Path.cwd().parent

CACHE_DIR = PROJECT_ROOT/"data"/"cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

### FUNCTIONS THAT LOAD THE DATA
def load_stock_data(
    ticker: str,
    refresh: bool = False,
) -> pd.DataFrame:
    """
    
    LOAD STOCK DATA FROM YAHOO FINANCE WITH LOCAL CACHING.

    Parameters
    ----------
    ticker : str
        STOCK TICKER SYMBOL EXAMPLE (MSFT, AAPL, NVDA, TSLA...)

    refresh : bool, default=False
        FORCE FRESH DOWNLOAD FROM YAHOO FINANCE.

    Returns
    -------
    pd.DataFrame
        STANDARDIZED STOCK DATASET.
    """

    TICKER = ticker.upper()

    cache_file = CACHE_DIR/f"{TICKER}.parquet"

    today = datetime.now().date()

    if cache_file.exists() and not refresh:
        modified_date = datetime.fromtimestamp(
            cache_file.stat().st_mtime
        ).date()

        if modified_date == today:
            return pd.read_parquet(cache_file)

    # DOWNLOAD THE STOCK DATA
    df = yf.download(
        TICKER,
        period="max",
        auto_adjust=False,
        progress=False,
    )

    # HANDLE MULTI-INDEX COLUMNS
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # CONVERT INDEX TO COLUMN
    df = df.reset_index()

    # STANDARDIZE COLUMN NAMES
    df.columns = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
    ]

    # ADD TICKER NAME
    df["ticker"] = TICKER

    # SAVE CACHE
    df.to_parquet(cache_file, index=False)

    return df


if __name__ == "__main__":
    stock = input("Enter the stock market name (MSFT, AAPL, NVDA, TSLA...): ")
    print(f"Downloading the {stock} stock dataset...")
    df = load_stock_data(stock)
    print(df.tail())