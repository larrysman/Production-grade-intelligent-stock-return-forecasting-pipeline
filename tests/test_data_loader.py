# ============== TEST - DATA LOADER TEST PIPELINE =================== #
"""
THIS IS TO VERIFY THAT EACH PYTHON MODULES WORKS WELL
- RETURNS A DATAFRAME
- IS NOT EMPTY
- CONTAINS EXPECTED COLUMNS
- CREATES A CACHE FILE
- RAISES ERRORS FOR INVALID INPUTS

THESE TESTS WILL EVENTUALLY BE EXECUTED AUTOMATICALLY BY:
- GITHUB ACTIONS
- PYTEST
EVERYTIME CODE IS PUSHED.
"""

# IMPORT DEPENDENCIES AND LIBARIES
import pandas as pd
import pytest
from stock_forecast_project.data_loader import (load_stock_data, CACHE_DIR)

## ============= COMPLETE TESTS FOR DATA LOADER ================ ##

## DEFINING THE TEST TICKER FOR THE TEST

TEST_TICKER = "NVDA"

def test_returns_dataframe():
    """
    FUNCTION SHOULD RETURN A PANDAS DATAFRAME
    """
    df = load_stock_data(
        ticker=TEST_TICKER
    )
    assert isinstance(
        df,
        pd.DataFrame,
    )


def test_dataframe_not_empty():
    """
    DOWNLOADED DATASET SHOULD CONTAIN ROWS
    """
    df = load_stock_data(
        ticker=TEST_TICKER
    )
    assert not df.empty


def test_expected_columns_exist():
    """
    VERIFY REQUIRED COLUMNS ARE PRESENT
    """
    df = load_stock_data(
        ticker=TEST_TICKER
    )
    expected_columns = {
        "date",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
        "ticker",
    }
    assert expected_columns.issubset(
        set(df.columns)
    )


def test_ticker_column():
    """
    VERIFY TICKER COLUMN CONTAINS ONLY MSFT
    """
    df = load_stock_data(
        ticker=TEST_TICKER
    )
    assert (
        df["ticker"]
        .eq(TEST_TICKER)
        .all()
    )


def test_invalid_ticker_type():
    """
    NON-STRING TICKERS SHOULD RAISE TYPEERROR
    """
    with pytest.raises(TypeError):
        load_stock_data(
            ticker=123
        )


def test_cache_file_exists():
    """
    VERIFY PARQUET CACHE FILE IS CREATED
    """  
    load_stock_data(
        ticker=TEST_TICKER,
        refresh=True,
    )
    cache_file = (
        CACHE_DIR/f"{TEST_TICKER}.parquet"
    )
    assert cache_file.exists()


def test_date_column_is_datetime():
    """
    VERIFY DATE COLUMN HAS DATETIME DTYPE
    """
    df = load_stock_data(
        ticker=TEST_TICKER
    )
    assert pd.api.types.is_datetime64_any_dtype(
        df["date"]
    )


def test_no_duplicate_dates():
    """
    VERIFY DATES ARE UNIQUE
    """
    df = load_stock_data(
        ticker=TEST_TICKER
    )
    assert (
        df["date"]
        .duplicated()
        .sum()
        == 0
    )