### -- STAGE 01 - DATA INGESTION - LOADING DATA DIRECTLY FROM THE YAHOO FINANCE WEBSITE -- ##
"""
MODULE TO LOAD STOCK DATA FROM THE YAHOO FINANCE WEBSITE WITH LOCAL PARQUET CACHING.
"""

### IMPORT RELEVANT LIBRARIES
from datetime import datetime
from pathlib import Path
import pandas as pd
import yfinance as yf

# =============================================================================
# FOLDER PATHS
# =============================================================================

try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
except NameError:
    PROJECT_ROOT = Path.cwd().parent

CACHE_DIR = PROJECT_ROOT/"data"/"cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# SINGLE STOCK DATA LOADER
# =============================================================================

def load_stock_data(
    ticker: str,
    refresh: bool = False,
) -> pd.DataFrame:
    """
    LOAD STOCK DATA FROM YAHOO FINANCE WITH LOCAL CACHING.

    Parameters
    ----------
    ticker : str
        STOCK TICKER SYMBOL STRINGS.
        Examples:
        - MSFT
        - AAPL
        - NVDA
        - TSLA

    refresh : bool, default=False
        FORCE A FRESH DOWNLOAD FROM YAHOO FINANCE EVEN IF A CACHED FILE EXISTS.

    Returns
    -------
    pd.DataFrame
        STANDARDIZED STOCK DATASETS.
    """

    if not isinstance(ticker, str):
        raise TypeError(
            "TICKER MUST BE A STRING: "
        )

    TICKER = ticker.upper()

    # date_str = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    # cache_file = CACHE_DIR/f"{TICKER}_{date_str}.parquet"
    cache_file = CACHE_DIR/f"{TICKER}.parquet"
    
    today = datetime.now().date()

    # -------------------------------------------------------------------------
    # LOAD FROM CACHE IF AVAILABLE
    # -------------------------------------------------------------------------
    if cache_file.exists() and not refresh:

        modified_date = datetime.fromtimestamp(
            cache_file.stat().st_mtime
        ).date()

        if modified_date == today:
            return pd.read_parquet(cache_file)

    # -------------------------------------------------------------------------
    # DOWNLOAD DATA
    # -------------------------------------------------------------------------
    df = yf.download(
        TICKER,
        period="max",
        auto_adjust=False,
        progress=False,
    )

    if df.empty:
        raise ValueError(
            f"NO DATA RETURNED FOR TICKER: '{TICKER}'."
        )

    # -------------------------------------------------------------------------
    # HANDLE MULTI-INDEX COLUMNS
    # -------------------------------------------------------------------------
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # -------------------------------------------------------------------------
    # RESET INDEX
    # -------------------------------------------------------------------------
    df = df.reset_index()

    # -------------------------------------------------------------------------
    # STANDARDIZE COLUMN NAMES
    # -------------------------------------------------------------------------
    df = df.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )

    # -------------------------------------------------------------------------
    # DATA CLEANING
    # -------------------------------------------------------------------------
    df["date"] = pd.to_datetime(df["date"])

    df = (
        df
        .sort_values("date")
        .drop_duplicates(subset=["date"])
        .reset_index(drop=True)
    )

    # -------------------------------------------------------------------------
    # ADD TICKER COLUMN
    # -------------------------------------------------------------------------
    df["ticker"] = TICKER

    # -------------------------------------------------------------------------
    # SAVE CACHE
    # -------------------------------------------------------------------------
    df.to_parquet(
        cache_file,
        index=False,
    )

    return df



# =============================================================================
# MULTI-TICKER DATA LOADER
# =============================================================================

def load_market_data(
    tickers: list[str],
    refresh: bool = False,
) -> pd.DataFrame:
    """
    LOAD MULTIPLE STOCKS AND COMBINE THEM INTO A SINGLE DATAFRAME

    Parameters
    ----------
    tickers : list[str]
        LIST OF TICKER SYMBOL

    Examples
    --------
    ["AAPL", "MSFT", "NVDA"]

    refresh : bool, default=False
        FORCE FRESH DOWNLOADS

    Returns
    -------
    pd.DataFrame
        COMBINED DATAFRAME CONTAINING ALL TICKERS
    """

    if not tickers:
        raise ValueError(
            "TICKERS LIST CANNOT BE EMPTY"
        )

    datasets = []

    for ticker in tickers:

        df = load_stock_data(
            ticker=ticker,
            refresh=refresh,
        )

        datasets.append(df)

    market_df = pd.concat(
        datasets,
        ignore_index=True,
    )

    market_df = market_df.sort_values(
        ["ticker", "date"]
    ).reset_index(drop=True)

    return market_df


# =============================================================================
# QUICK TEST
# =============================================================================

# if __name__ == "__main__":
#     ticker = input("Enter the stock market name (MSFT, AAPL, NVDA, TSLA...): ")
#     print(f"Downloading the {ticker} stock dataset...")
#     df = load_stock_data(ticker=ticker)
#     print(df.tail())
#     print(f"The shape of the downloaded {ticker.upper()} stock dataset is {df.shape}.")

# if __name__ == "__main__":
#     market_df = load_market_data(
#         tickers=[
#             "AAPL",
#             "MSFT",
#             "NVDA",
#         ]
#     )

#     print(market_df.head())
#     print(market_df.shape)