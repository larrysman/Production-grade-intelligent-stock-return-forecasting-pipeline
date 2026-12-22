# STAGE 9.1 ============== BACKTESTING PERFORMANCE METRICS ===================== #

"""
BACKTESTING PERFORMANCE METRICS

Reusable utilities for calculating financial performance and risk metrics

Provides:
- Total return.
- Annualized return.
- Annualized volatility.
- Sharpe ratio.
- Maximum drawdown.
- Profitable-period rate.
- Market exposure.
- Position turnover.
- Directional accuracy.
- Strategy versus benchmark comparison.

All returns are expressed as decimal fractions.
Example:
    0.01 represents 1%.
The module evaluates historical performance
"""

# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================
import numpy as np
import pandas as pd

# =============================================================================
# VALIDATE RETURN SERIES
# =============================================================================
def validate_returns(
    returns: pd.Series,
) -> pd.Series:
    """
    Validate a series of historical simple investment returns
    """

    if not isinstance(returns, pd.Series):
        raise TypeError("RETURNS MUST BE A PANDAS SERIES")

    if returns.empty:
        raise ValueError("RETURN SERIES CANNOT BE EMPTY")

    if not pd.api.types.is_numeric_dtype(returns):
        raise TypeError("RETURNS MUST CONTAIN NUMERICAL VALUES")

    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("RETURNS CONTAIN INVALID VALUES")

    if (returns < -1).any():
        raise ValueError("SIMPLE RETURNS CANNOT BE BELOW -100%")

    return returns.astype(float)


# =============================================================================
# TOTAL RETURN
# =============================================================================
def calculate_total_return(
    returns: pd.Series,
) -> float:
    """
    Calculate compounded total return over the evaluation period
    """

    returns = validate_returns(returns)
    total_return = ((1 + returns).prod() - 1)

    return float(total_return)


# =============================================================================
# ANNUALIZED RETURN
# =============================================================================
def calculate_annualized_return(
    returns: pd.Series,
    periods_per_year: int = 252
) -> float:
    """
    Calculate annualized compounded return
    Assumes a specified number of observations per year
    """

    returns = validate_returns(returns)

    if periods_per_year < 1:
        raise ValueError("PERIODS_PER_YEAR MUST BE POSITIVE")

    total_return = calculate_total_return(returns)

    number_of_periods = len(returns)

    annualized_return = ((1 + total_return) ** (periods_per_year/number_of_periods) - 1)

    return float(annualized_return)


# =============================================================================
# ANNUALIZED VOLATILITY
# =============================================================================
def calculate_annualized_volatility(
    returns: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """
    Calculate annualized volatility using sample standard deviation
    """

    returns = validate_returns(returns)

    if periods_per_year < 1:
        raise ValueError("PERIODS_PER_YEAR MUST BE POSITIVE")

    if len(returns) < 2:
        return np.nan

    annualized_volatility = (
        returns.std(ddof=1)
        * np.sqrt(periods_per_year)
    )

    return float(annualized_volatility)


# =============================================================================
# SHARPE RATIO
# =============================================================================
def calculate_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Calculate annualized Sharpe ratio.

    risk_free_rate:
        Annual risk-free rate expressed
        as a decimal fraction.

    Example:
        0.03 represents 3% annually.

    Returns np.nan when volatility
    cannot be meaningfully calculated.
    """

    returns = validate_returns(returns)

    if periods_per_year < 1:
        raise ValueError("PERIODS_PER_YEAR MUST BE POSITIVE")

    if not np.isfinite(risk_free_rate):
        raise ValueError("RISK-FREE RATE MUST BE FINITE")

    if risk_free_rate <= -1:
        raise ValueError("ANNUAL RISK-FREE RATE MUST BE GREATER THAN -100%")

    if len(returns) < 2:
        return np.nan

    # CONVERT ANNUAL RISK-FREE RATE TO A PER-PERIOD RATE
    periodic_risk_free_rate = (
        (1 + risk_free_rate)
        ** (1 / periods_per_year)
        - 1
    )

    excess_returns = (
        returns
        - periodic_risk_free_rate
    )

    volatility = returns.std(
        ddof=1
    )

    if volatility == 0:
        return np.nan

    sharpe_ratio = (
        excess_returns.mean()
        / volatility
    ) * np.sqrt(periods_per_year)

    return float(sharpe_ratio)


# =============================================================================
# MAXIMUM DRAWDOWN
# =============================================================================
def calculate_max_drawdown(
    returns: pd.Series,
) -> float:
    """
    Calculate the maximum historical
    peak-to-trough decline.

    Returns a negative decimal value
    or zero when no drawdown occurs
    """

    returns = validate_returns(returns)

    # CONSTRUCT EQUITY CURVE
    cumulative_wealth = (
        (1 + returns).cumprod()
    )

    # INCLUDE INITIAL WEALTH OF ONE
    wealth_values = np.concatenate(
        (
            [1.0],
            cumulative_wealth.to_numpy()
        )
    )

    # CALCULATE RUNNING PEAK
    running_peak = np.maximum.accumulate(wealth_values)

    # CALCULATE DRAWDOWN
    drawdown = (wealth_values/running_peak - 1)

    return float(drawdown.min())


# =============================================================================
# PROFITABLE PERIOD RATE
# =============================================================================
def calculate_profitable_period_rate(
    returns: pd.Series,
) -> float:
    """
    Calculate the proportion of
    evaluation periods with positive returns

    Zero-return periods are included
    in the denominator
    """

    returns = validate_returns(returns)

    profitable_period_rate = (
        (returns > 0).mean()
    )

    return float(profitable_period_rate)


# =============================================================================
# MARKET EXPOSURE
# =============================================================================
def calculate_market_exposure(
    positions: pd.Series,
) -> float:
    """
    Calculate the proportion of periods
    during which the strategy was invested.

    Position:
        1 = LONG
        0 = CASH
    """

    if not isinstance(positions, pd.Series):
        raise TypeError("POSITIONS MUST BE A PANDAS SERIES")

    if positions.empty:
        raise ValueError("POSITIONS CANNOT BE EMPTY")

    if not positions.isin([0, 1]).all():
        raise ValueError("POSITIONS MUST CONTAIN ONLY ZERO OR ONE")

    exposure = (positions.mean())

    return float(exposure)


# =============================================================================
# POSITION TURNOVER
# =============================================================================
def calculate_position_turnover(
    positions: pd.Series,
) -> float:
    """
    Calculate total absolute position turnover.

    Assumes the strategy begins with a cash position
    """

    if not isinstance(positions, pd.Series):
        raise TypeError("POSITIONS MUST BE A PANDAS SERIES")

    if positions.empty:
        raise ValueError("POSITIONS CANNOT BE EMPTY")

    if not positions.isin([0, 1]).all():
        raise ValueError("POSITIONS MUST CONTAIN ONLY ZERO OR ONE")

    previous_positions = (
        positions
        .shift(1)
        .fillna(0)
    )

    turnover = (
        positions
        - previous_positions
    ).abs().sum()

    return float(turnover)


# =============================================================================
# DIRECTIONAL FORECASTING ACCURACY
# =============================================================================
def calculate_directional_accuracy(
    predicted_returns: pd.Series,
    actual_returns: pd.Series,
) -> float:
    """
    Calculate the proportion of forecasts with correctly predicted return direction.

    Uses:
        Positive = UP
        Negative = DOWN
        Zero = FLAT
    """

    if not isinstance(predicted_returns, pd.Series):
        raise TypeError("PREDICTED RETURNS MUST BE A PANDAS SERIES")

    if not isinstance(actual_returns, pd.Series):
        raise TypeError("ACTUAL RETURNS MUST BE A PANDAS SERIES")

    if len(predicted_returns) != len(actual_returns):
        raise ValueError("PREDICTED AND ACTUAL RETURNS MUST HAVE THE SAME LENGTH")

    predicted_returns = validate_returns(predicted_returns)

    actual_returns = validate_returns(actual_returns)

    predicted_direction = np.sign(
        predicted_returns.to_numpy()
    )

    actual_direction = np.sign(
        actual_returns.to_numpy()
    )

    directional_accuracy = (
        predicted_direction
        == actual_direction
    ).mean()

    return float(directional_accuracy)


# =============================================================================
# COMPREHENSIVE RETURN METRICS
# =============================================================================
def calculate_performance_metrics(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> dict:
    """
    Calculate the main financial performance and risk metrics.
    """

    returns = validate_returns(returns)

    metrics = {
        "total_return": calculate_total_return(
            returns
        ),

        "annualized_return": calculate_annualized_return(
            returns,
            periods_per_year=periods_per_year,
        ),

        "annualized_volatility": calculate_annualized_volatility(
            returns,
            periods_per_year=periods_per_year,
        ),

        "sharpe_ratio": calculate_sharpe_ratio(
            returns,
            risk_free_rate=risk_free_rate,
            periods_per_year=periods_per_year,
        ),

        "max_drawdown": calculate_max_drawdown(
            returns
        ),

        "profitable_period_rate": calculate_profitable_period_rate(
            returns
        ),
    }

    return metrics


# =============================================================================
# COMPARE STRATEGY AND BENCHMARK PERFORMANCE
# =============================================================================
def compare_backtest_performance(
    backtest_df: pd.DataFrame,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """
    Compare the financial performance of the strategy and buy-and-hold benchmark.

    Requires the output of run_backtest() from backtesting.py.

    Returns
    -------
    pd.DataFrame
        Metrics for both approaches.
    """

    if not isinstance(backtest_df, pd.DataFrame):
        raise TypeError("BACKTEST RESULTS MUST BE A PANDAS DATAFRAME")

    if backtest_df.empty:
        raise ValueError("BACKTEST RESULTS CANNOT BE EMPTY")

    required_columns = {
        "net_strategy_return",
        "benchmark_return",
        "position",
        "predicted_return",
        "next_day_return",
    }

    missing_columns = (
        required_columns - set(backtest_df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"MISSING REQUIRED COLUMNS: {missing_columns}"
        )

    # -------------------------------------------------------------
    # STRATEGY PERFORMANCE
    # -------------------------------------------------------------
    strategy_metrics = calculate_performance_metrics(
        returns=backtest_df["net_strategy_return"],
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )

    # -------------------------------------------------------------
    # BUY-AND-HOLD PERFORMANCE
    # -------------------------------------------------------------
    benchmark_metrics = calculate_performance_metrics(
        returns=backtest_df["benchmark_return"],
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )

    # -------------------------------------------------------------
    # BUILD PERFORMANCE COMPARISON
    # -------------------------------------------------------------
    comparison_df = pd.DataFrame(
        {
            "strategy": strategy_metrics,
            "benchmark": benchmark_metrics,
        }
    )

    comparison_df.index.name = "metric"

    return comparison_df


# =============================================================================
# CALCULATE FORECAST AND STRATEGY DIAGNOSTICS
# =============================================================================
def calculate_backtest_diagnostics(
    backtest_df: pd.DataFrame,
) -> dict:
    """
    Calculate forecasting and strategy diagnostics for further interpretation
    """

    required_columns = {
        "predicted_return",
        "next_day_return",
        "position",
        "turnover",
    }

    if not isinstance(backtest_df, pd.DataFrame):
        raise TypeError("BACKTEST RESULTS MUST BE A PANDAS DATAFRAME")

    if backtest_df.empty:
        raise ValueError("BACKTEST RESULTS CANNOT BE EMPTY")

    missing_columns = (
        required_columns - set(backtest_df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"MISSING REQUIRED COLUMNS: {missing_columns}"
        )

    # VALIDATE METRICS INPUTS
    predicted = validate_returns(
        backtest_df["predicted_return"]
    )

    actual = validate_returns(
        backtest_df["next_day_return"]
    )

    if len(predicted) != len(actual):
        raise ValueError("PREDICTIONS AND ACTUAL RETURNS MUST ALIGN")

    # CALCULATE DIAGNOSTICS
    diagnostics = {
        "directional_accuracy": calculate_directional_accuracy(
            predicted_returns=predicted,
            actual_returns=actual,
        ),

        "market_exposure": calculate_market_exposure(
            backtest_df["position"]
        ),

        "total_turnover": calculate_position_turnover(
            backtest_df["position"]
        ),

        "number_of_observations": len(
            backtest_df
        ),
    }

    return diagnostics