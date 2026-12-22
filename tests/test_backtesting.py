# STAGE 9 ================= TESTING FOR BACKTESTING ============================ #

"""
TEST BACKTESTING PIPELINE

THE GOAL IS TO TEST:

Historical Predictions
    ↓
Backtest Validation
    ↓
Trading Positions
    ↓
Transaction Costs
    ↓
Strategy Returns
    ↓
Cumulative Returns
    ↓
Financial Performance Metrics
    ↓
Forecasting Diagnostics
    ↓
Complete Backtesting Pipeline

ALL WORKS CORRECTLY.

The tests validate both mathematical calculation and historical forecasting integration.

To run from the terminal:
pytest tests/test_backtesting.py -v
uv run pytest tests/test_backtesting.py -v
"""

# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================

from functools import lru_cache
import numpy as np
import pandas as pd
import pytest

from stock_forecast_project.backtesting import (
    validate_backtest_data,
    generate_trading_positions,
    calculate_strategy_returns,
    calculate_cumulative_returns,
    run_backtest,
)

from stock_forecast_project.backtest_metrics import (
    validate_returns,
    calculate_total_return,
    calculate_annualized_return,
    calculate_annualized_volatility,
    calculate_sharpe_ratio,
    calculate_max_drawdown,
    calculate_profitable_period_rate,
    calculate_market_exposure,
    calculate_position_turnover,
    calculate_directional_accuracy,
    calculate_performance_metrics,
    compare_backtest_performance,
    calculate_backtest_diagnostics,
)

from stock_forecast_project.backtest_pipeline import (
    prepare_backtest_dataset,
    generate_historical_predictions,
    run_backtest_pipeline,
)

from stock_forecast_project.model_utils import (
    load_trained_model,
)


# =============================================================================
# TEST CONFIGURATION
# =============================================================================

TEST_TICKER = "MSFT"

TEST_MODEL = "random_forest"

TEST_VERSION = "v2"

PERIOD_SELECTED = 3

INITIAL_TRAIN_SIZE = 0.80

RETRAIN_EVERY = 50

TRANSACTION_COST = 0.001

RISK_FREE_RATE = 0.0

PERIODS_PER_YEAR = 252


# =============================================================================
# SMALL DATASET FOR TESTING CALCULATIONS
# =============================================================================

def get_test_backtest_data():
    """
    Simple historical observations for verifying financial calculations.

    These values are test inputs, not actual market observations.
    """

    df = pd.DataFrame(
        {
            "date": pd.date_range(
                start="2025-01-01",
                periods=5,
                freq="D",
            ),

            "predicted_return": [
                0.02,
                -0.01,
                0.03,
                -0.02,
                0.01,
            ],

            "next_day_return": [
                0.01,
                -0.02,
                -0.01,
                0.03,
                0.02,
            ],
        }
    )

    return df


# =============================================================================
# TEST BACKTEST DATA VALIDATION
# =============================================================================
# TEST 01
def test_validate_backtest_data():

    df = get_test_backtest_data()

    validated_df = validate_backtest_data(
        df
    )

    assert isinstance(
        validated_df,
        pd.DataFrame,
    )

    assert not validated_df.empty

    assert len(validated_df) == 5

    assert "predicted_return" in validated_df.columns

    assert "next_day_return" in validated_df.columns


# =============================================================================
# TEST INVALID BACKTEST DATA
# =============================================================================
# TEST 02
def test_invalid_backtest_data():

    df = get_test_backtest_data()

    df.loc[0, "predicted_return"] = np.nan

    with pytest.raises(ValueError):

        validate_backtest_data(
            df
        )


# =============================================================================
# TEST TRADING POSITION GENERATION
# =============================================================================
# TEST 03
def test_generate_trading_positions():

    df = get_test_backtest_data()

    positions_df = generate_trading_positions(
        df
    )

    expected_positions = [
        1,
        0,
        1,
        0,
        1,
    ]

    assert (
        positions_df["position"].tolist()
        == expected_positions
    )


# =============================================================================
# TEST STRATEGY RETURNS
# =============================================================================
# TEST 04
def test_calculate_strategy_returns():

    df = get_test_backtest_data()

    df = generate_trading_positions(
        df
    )

    results_df = calculate_strategy_returns(
        df=df,
        transaction_cost=TRANSACTION_COST,
    )

    # EXPECTED GROSS RETURNS
    expected_gross_returns = np.array(
        [
            0.01,
            0.00,
            -0.01,
            0.00,
            0.02,
        ]
    )

    assert np.allclose(
        results_df["gross_strategy_return"],
        expected_gross_returns,
    )

    # EXPECTED TRANSACTION COSTS
    expected_costs = np.array(
        [
            0.001,
            0.001,
            0.001,
            0.001,
            0.001,
        ]
    )

    assert np.allclose(
        results_df["trading_cost"],
        expected_costs,
    )

    # EXPECTED NET RETURNS
    expected_net_returns = (
        expected_gross_returns
        - expected_costs
    )

    assert np.allclose(
        results_df["net_strategy_return"],
        expected_net_returns,
    )


# =============================================================================
# TEST INVALID TRANSACTION COSTS
# =============================================================================
# TEST 05
def test_invalid_transaction_cost():

    df = get_test_backtest_data()

    df = generate_trading_positions(
        df
    )

    with pytest.raises(ValueError):

        calculate_strategy_returns(
            df=df,
            transaction_cost=-0.01,
        )


# =============================================================================
# TEST CUMULATIVE RETURNS
# =============================================================================
# TEST 06
def test_calculate_cumulative_returns():

    df = get_test_backtest_data()

    df = generate_trading_positions(
        df
    )

    df = calculate_strategy_returns(
        df=df,
        transaction_cost=TRANSACTION_COST,
    )

    results_df = calculate_cumulative_returns(
        df
    )

    expected_cumulative_return = (
        (1 + results_df["net_strategy_return"])
        .prod()
        - 1
    )

    actual_cumulative_return = (
        results_df["net_cumulative_return"]
        .iloc[-1]
    )

    assert np.isclose(
        actual_cumulative_return,
        expected_cumulative_return,
    )

    assert "benchmark_cumulative_return" in (
        results_df.columns
    )


# =============================================================================
# TEST COMPLETE BACKTEST CALCULATION
# =============================================================================
# TEST 07
def test_run_backtest():

    df = get_test_backtest_data()

    results_df = run_backtest(
        predictions_df=df,
        transaction_cost=TRANSACTION_COST,
    )

    assert isinstance(
        results_df,
        pd.DataFrame,
    )

    assert not results_df.empty

    assert "position" in results_df.columns

    assert "net_strategy_return" in results_df.columns

    assert "benchmark_return" in results_df.columns


# =============================================================================
# TEST TOTAL RETURN
# =============================================================================
# TEST 08
def test_total_return():

    returns = pd.Series(
        [
            0.10,
            -0.05,
            0.02,
        ]
    )

    actual_return = calculate_total_return(
        returns
    )

    expected_return = (
        1.10 * 0.95 * 1.02
        - 1
    )

    assert np.isclose(
        actual_return,
        expected_return,
    )


# =============================================================================
# TEST ANNUALIZED RETURN
# =============================================================================
# TEST 09
def test_annualized_return():

    returns = pd.Series(
        [
            0.01,
            0.02,
            -0.01,
            0.03,
        ]
    )

    annualized_return = calculate_annualized_return(
        returns=returns,
        periods_per_year=PERIODS_PER_YEAR,
    )

    assert isinstance(
        annualized_return,
        float,
    )

    assert np.isfinite(
        annualized_return
    )


# =============================================================================
# TEST ANNUALIZED VOLATILITY
# =============================================================================
# TEST 10
def test_annualized_volatility():

    returns = pd.Series(
        [
            0.01,
            -0.02,
            0.03,
            -0.01,
        ]
    )

    volatility = calculate_annualized_volatility(
        returns=returns,
        periods_per_year=PERIODS_PER_YEAR,
    )

    expected_volatility = (
        returns.std(ddof=1)
        * np.sqrt(PERIODS_PER_YEAR)
    )

    assert np.isclose(
        volatility,
        expected_volatility,
    )


# =============================================================================
# TEST SHARPE RATIO
# =============================================================================
# TEST 11
def test_sharpe_ratio():

    returns = pd.Series(
        [
            0.01,
            -0.02,
            0.03,
            -0.01,
        ]
    )

    sharpe_ratio = calculate_sharpe_ratio(
        returns=returns,
        risk_free_rate=RISK_FREE_RATE,
        periods_per_year=PERIODS_PER_YEAR,
    )

    assert isinstance(
        sharpe_ratio,
        float,
    )

    assert np.isfinite(
        sharpe_ratio
    )


# =============================================================================
# TEST ZERO VOLATILITY
# =============================================================================
# TEST 12
def test_zero_volatility_sharpe():

    returns = pd.Series(
        [
            0.0,
            0.0,
            0.0,
        ]
    )

    sharpe_ratio = calculate_sharpe_ratio(
        returns=returns,
        risk_free_rate=0.0,
    )

    assert np.isnan(
        sharpe_ratio
    )


# =============================================================================
# TEST MAXIMUM DRAWDOWN
# =============================================================================
# TEST 13
def test_max_drawdown():

    returns = pd.Series(
        [
            0.10,
            -0.20,
            0.05,
        ]
    )

    max_drawdown = calculate_max_drawdown(
        returns
    )

    assert np.isclose(
        max_drawdown,
        -0.20,
    )


# =============================================================================
# TEST PROFITABLE PERIOD RATE
# =============================================================================
# TEST 14
def test_profitable_period_rate():

    returns = pd.Series(
        [
            0.01,
            -0.02,
            0.03,
            0.00,
        ]
    )

    profitable_rate = calculate_profitable_period_rate(
        returns
    )

    assert np.isclose(
        profitable_rate,
        0.50,
    )


# =============================================================================
# TEST MARKET EXPOSURE
# =============================================================================
# TEST 15
def test_market_exposure():

    positions = pd.Series(
        [
            1,
            0,
            1,
            0,
            1,
        ]
    )

    exposure = calculate_market_exposure(
        positions
    )

    assert np.isclose(
        exposure,
        0.60,
    )


# =============================================================================
# TEST POSITION TURNOVER
# =============================================================================
# TEST 16
def test_position_turnover():

    positions = pd.Series(
        [
            1,
            0,
            1,
            0,
            1,
        ]
    )

    turnover = calculate_position_turnover(
        positions
    )

    assert turnover == 5.0


# =============================================================================
# TEST DIRECTIONAL ACCURACY
# =============================================================================
# TEST 17
def test_directional_accuracy():

    predicted_returns = pd.Series(
        [
            0.01,
            -0.02,
            0.03,
            -0.01,
        ]
    )

    actual_returns = pd.Series(
        [
            0.02,
            -0.01,
            -0.02,
            -0.03,
        ]
    )

    accuracy = calculate_directional_accuracy(
        predicted_returns=predicted_returns,
        actual_returns=actual_returns,
    )

    assert np.isclose(
        accuracy,
        0.75,
    )


# =============================================================================
# TEST PERFORMANCE METRICS
# =============================================================================
# TEST 18
def test_performance_metrics():

    returns = pd.Series(
        [
            0.01,
            -0.02,
            0.03,
            0.01,
        ]
    )

    metrics = calculate_performance_metrics(
        returns=returns,
        risk_free_rate=RISK_FREE_RATE,
        periods_per_year=PERIODS_PER_YEAR,
    )

    assert isinstance(
        metrics,
        dict,
    )

    assert "total_return" in metrics

    assert "annualized_return" in metrics

    assert "annualized_volatility" in metrics

    assert "sharpe_ratio" in metrics

    assert "max_drawdown" in metrics


# =============================================================================
# TEST STRATEGY AND BENCHMARK COMPARISON
# =============================================================================
# TEST 19
def test_compare_backtest_performance():

    df = get_test_backtest_data()

    backtest_df = run_backtest(
        predictions_df=df,
        transaction_cost=TRANSACTION_COST,
    )

    comparison_df = compare_backtest_performance(
        backtest_df=backtest_df,
        risk_free_rate=RISK_FREE_RATE,
        periods_per_year=PERIODS_PER_YEAR,
    )

    assert isinstance(
        comparison_df,
        pd.DataFrame,
    )

    assert "strategy" in comparison_df.columns

    assert "benchmark" in comparison_df.columns

    assert "total_return" in comparison_df.index


# =============================================================================
# TEST FORECASTING DIAGNOSTICS
# =============================================================================
# TEST 20
def test_backtest_diagnostics():

    df = get_test_backtest_data()

    backtest_df = run_backtest(
        predictions_df=df,
        transaction_cost=TRANSACTION_COST,
    )

    diagnostics = calculate_backtest_diagnostics(
        backtest_df
    )

    assert isinstance(
        diagnostics,
        dict,
    )

    assert "directional_accuracy" in diagnostics

    assert "market_exposure" in diagnostics

    assert "total_turnover" in diagnostics

    assert diagnostics["number_of_observations"] == 5


# =============================================================================
# PREPARE HISTORICAL BACKTEST DATA
# =============================================================================
@lru_cache(maxsize=1)
def get_test_historical_dataset():
    """
    Prepare actual historical MSFT data
    for integration testing.
    """

    return prepare_backtest_dataset(
        ticker=TEST_TICKER,
        period_selected=PERIOD_SELECTED,
    )


# =============================================================================
# LOAD TRAINED MODEL
# =============================================================================
@lru_cache(maxsize=1)
def get_test_model():
    """
    Load the existing trained model.

    No model training is performed here.
    """

    return load_trained_model(
        model_name=TEST_MODEL,
        version=TEST_VERSION,
        ticker=TEST_TICKER,
    )


# =============================================================================
# TEST HISTORICAL DATASET PREPARATION
# =============================================================================
# TEST 21
def test_prepare_backtest_dataset():

    feature_df = get_test_historical_dataset()

    assert isinstance(
        feature_df,
        pd.DataFrame,
    )

    assert not feature_df.empty

    assert "date" in feature_df.columns

    assert "next_day_return" in feature_df.columns


# =============================================================================
# TEST HISTORICAL PREDICTION GENERATION
# =============================================================================
# TEST 22
def test_historical_predictions():

    feature_df = get_test_historical_dataset()

    trained_model = get_test_model()

    predictions_df = generate_historical_predictions(
        feature_df=feature_df,
        trained_model=trained_model,
        initial_train_size=INITIAL_TRAIN_SIZE,
        retrain_every=RETRAIN_EVERY,
    )

    assert isinstance(
        predictions_df,
        pd.DataFrame,
    )

    assert not predictions_df.empty

    assert "predicted_return" in predictions_df.columns

    assert "next_day_return" in predictions_df.columns

    assert np.isfinite(
        predictions_df["predicted_return"]
    ).all()

    # VERIFY TRAINING DATA PRECEDES PREDICTIONS
    assert (
        pd.to_datetime(
            predictions_df["training_end_date"]
        )
        <
        pd.to_datetime(
            predictions_df["date"]
        )
    ).all()


# =============================================================================
# RUN COMPLETE PIPELINE ONCE
# =============================================================================
@lru_cache(maxsize=1)
def get_test_backtest_pipeline():

    return run_backtest_pipeline(
        ticker=TEST_TICKER,
        model_name=TEST_MODEL,
        version=TEST_VERSION,
        period_selected=PERIOD_SELECTED,
        initial_train_size=INITIAL_TRAIN_SIZE,
        retrain_every=RETRAIN_EVERY,
        transaction_cost=TRANSACTION_COST,
        risk_free_rate=RISK_FREE_RATE,
        periods_per_year=PERIODS_PER_YEAR,
    )


# =============================================================================
# TEST COMPLETE BACKTEST PIPELINE
# =============================================================================
# TEST 23
def test_run_backtest_pipeline():

    results = get_test_backtest_pipeline()

    assert isinstance(
        results,
        dict,
    )

    assert "predictions" in results

    assert "backtest" in results

    assert "performance" in results

    assert "diagnostics" in results

    assert "metadata" in results

    assert not results["predictions"].empty

    assert not results["backtest"].empty


# =============================================================================
# TEST PIPELINE OUTPUT CONSISTENCY
# =============================================================================
# TEST 24
def test_backtest_pipeline_consistency():

    results = get_test_backtest_pipeline()

    predictions_df = results["predictions"]

    backtest_df = results["backtest"]

    metadata = results["metadata"]

    assert (
        len(predictions_df)
        == len(backtest_df)
    )

    assert (
        metadata["number_of_predictions"]
        == len(predictions_df)
    )

    assert np.allclose(
        backtest_df["net_strategy_return"],
        backtest_df["gross_strategy_return"]
        - backtest_df["trading_cost"],
    )