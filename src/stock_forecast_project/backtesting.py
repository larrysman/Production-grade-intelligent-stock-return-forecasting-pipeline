# STAGE 9 =================== BACKTESTING ======================== #

"""
BACKTESTING AND TRADING STRATEGY EVALUATION

CORE BACKTESTING UTILITIES AND PROVIDES REUSABLE FUNCTIONS FOR:
- Validating historical prediction data.
- Generating trading positions.
- Calculating gross strategy returns.
- Accounting for transaction costs.
- Calculating cumulative strategy performance.

Strategy:
    Long position when predicted_return > 0.
    Cash position otherwise.

Trading positions:
    1 = LONG
    0 = CASH

"""

# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================
import numpy as np
import pandas as pd

# =============================================================================
# VALIDATE BACKTEST DATASET
# =============================================================================
def validate_backtest_data(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Validate historical predictions
    and realized next-session returns.

    Required columns
    ----------------
    date
    predicted_return
    next_day_return
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "BACKTEST DATA MUST BE A PANDAS DATAFRAME"
        )

    if df.empty:
        raise ValueError(
            "BACKTEST DATAFRAME CANNOT BE EMPTY"
        )

    required_columns = {
        "date",
        "predicted_return",
        "next_day_return",
    }

    missing_columns = (
        required_columns - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"MISSING REQUIRED COLUMNS: {missing_columns}"
        )

    # CREATE A COPY
    df = df.copy()

    # VALIDATE DATES
    df["date"] = pd.to_datetime(
        df["date"]
    )

    if df["date"].isna().any():
        raise ValueError("BACKTEST DATA CONTAINS INVALID DATES")

    if df["date"].duplicated().any():
        raise ValueError("BACKTEST DATES MUST BE UNIQUE")

    # SORT CHRONOLOGICALLY
    df = (
        df.sort_values("date")
        .reset_index(drop=True)
    )

    # VALIDATE NUMERICAL COLUMNS
    numerical_columns = ["predicted_return", "next_day_return"]

    for column in numerical_columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(f"{column} MUST CONTAIN NUMERICAL VALUES")

        if not np.isfinite(
            df[column].to_numpy(dtype=float)
        ).all():
            raise ValueError(f"{column} CONTAINS INVALID VALUES")

    # SIMPLE RETURNS CANNOT BE BELOW -100%
    if (df["next_day_return"] < -1).any():
        raise ValueError("REALIZED SIMPLE RETURNS CANNOT BE BELOW -100%")

    return df


# =============================================================================
# GENERATE TRADING POSITIONS
# =============================================================================
def generate_trading_positions(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate trading positions based on predicted next-session returns

    Trading strategy
    ----------------
    Predicted return > 0: LONG
    Predicted return <= 0: CASH
    """

    df = validate_backtest_data(df)

    # GENERATE POSITIONS
    df["position"] = np.where(
        df["predicted_return"] > 0,
        1,
        0,
    )

    return df


# =============================================================================
# CALCULATE STRATEGY RETURNS
# =============================================================================
def calculate_strategy_returns(
    df: pd.DataFrame,
    transaction_cost: float,
) -> pd.DataFrame:
    """
    Calculate trading strategy returns after accounting for transaction costs

    Parameters
    ----------
    df: pd.DataFrame
        Historical predictions and positions

    transaction_cost: float
        Proportional transaction cost per unit of position turnover

        Example:
        0.001 = 0.10% transaction cost

    Returns
    -------
    pd.DataFrame
        Strategy returns and related information
    """

    # VALIDATE TRANSACTION COST
    if not np.isfinite(transaction_cost):
        raise ValueError("TRANSACTION COST MUST BE FINITE")

    if not 0 <= transaction_cost < 1:
        raise ValueError("TRANSACTION COST MUST BE BETWEEN ZERO AND ONE")

    # ENSURE VALID POSITIONS
    df = validate_backtest_data(df)

    if "position" not in df.columns:
        raise ValueError("TRADING POSITION COLUMN IS MISSING")

    if not df["position"].isin([0, 1]).all():
        raise ValueError("POSITIONS MUST CONTAIN ONLY ZERO OR ONE")

    # -------------------------------------------------------------
    # PREVIOUS POSITION
    # -------------------------------------------------------------
    df["previous_position"] = (
        df["position"]
        .shift(1)
        .fillna(0)
        .astype(int)
    )

    # -------------------------------------------------------------
    # POSITION TURNOVER
    # -------------------------------------------------------------
    df["turnover"] = (df["position"] - df["previous_position"]).abs()

    # -------------------------------------------------------------
    # TRANSACTION COST
    # -------------------------------------------------------------
    df["trading_cost"] = (df["turnover"] * transaction_cost)

    # -------------------------------------------------------------
    # GROSS STRATEGY RETURNS
    # -------------------------------------------------------------
    df["gross_strategy_return"] = (df["position"] * df["next_day_return"])

    # -------------------------------------------------------------
    # NET STRATEGY RETURNS
    # -------------------------------------------------------------
    df["net_strategy_return"] = (df["gross_strategy_return"] - df["trading_cost"])

    # -------------------------------------------------------------
    # BUY-AND-HOLD BENCHMARK
    # -------------------------------------------------------------
    df["benchmark_return"] = (df["next_day_return"])

    return df


# =============================================================================
# CALCULATE CUMULATIVE RETURNS
# =============================================================================
def calculate_cumulative_returns(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate compounded cumulative
    returns for the trading strategy
    and buy-and-hold benchmark.
    """

    required_columns = {
        "gross_strategy_return",
        "net_strategy_return",
        "benchmark_return"
    }

    missing_columns = (required_columns - set(df.columns))

    if missing_columns:
        raise ValueError(f"MISSING RETURN COLUMNS: {missing_columns}")

    df = df.copy()
    
    # GROSS CUMULATIVE RETURNS

    df["gross_cumulative_return"] = (
        (1 + df["gross_strategy_return"])
        .cumprod()
        - 1
    )

    # NET CUMULATIVE RETURNS
    df["net_cumulative_return"] = (
        (1 + df["net_strategy_return"])
        .cumprod()
        - 1
    )

    # BENCHMARK CUMULATIVE RETURNS
    df["benchmark_cumulative_return"] = (
        (1 + df["benchmark_return"])
        .cumprod()
        - 1
    )

    return df


# =============================================================================
# RUN BACKTEST
# =============================================================================
def run_backtest(
    predictions_df: pd.DataFrame,
    transaction_cost: float
) -> pd.DataFrame:
    """
    Execute the complete backtesting calculation

    Input:
        Historical out-of-sample predictions and their realized next-session returns

    Returns:
        DataFrame containing positions, trading costs, returns,
        and cumulative performance
    """

    # STEP 1: VALIDATE HISTORICAL DATA
    df = validate_backtest_data(predictions_df)

    # STEP 2: GENERATE POSITIONS
    df = generate_trading_positions(df)

    # STEP 3: CALCULATE STRATEGY RETURNS
    df = calculate_strategy_returns(
        df=df,
        transaction_cost=transaction_cost
    )

    # STEP 4: CALCULATE CUMULATIVE RETURNS
    df = calculate_cumulative_returns(df)

    return df