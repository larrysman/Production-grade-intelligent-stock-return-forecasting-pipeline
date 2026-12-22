# STAGE 9.3 ========================== BACKTESTING PIPELINE =========================== #

"""
BACKTESTING PIPELINE

This module connects:

1. Historical stock data.
2. Feature engineering.
3. Trained model configuration.
4. Chronological historical forecasting.
5. Backtesting calculations.
6. Financial performance metrics.
7. Forecasting diagnostics.

The objective is to evaluate historical
out-of-sample forecasting performance
and hypothetical economic usefulness.

No reports are saved in this module.
"""

# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================

import numpy as np
import pandas as pd

from sklearn.base import clone
from stock_forecast_project.data_loader import (load_stock_data)
from stock_forecast_project.feature_eng_pipeline import (building_features)
from stock_forecast_project.model_utils import (
    splitting_df_into_features_target,
    load_trained_model,
)
from stock_forecast_project.backtesting import (run_backtest)
from stock_forecast_project.backtest_metrics import (
    compare_backtest_performance,
    calculate_backtest_diagnostics,
)


# =============================================================================
# SUPPORTED MODELS
# =============================================================================

SUPPORTED_MODELS = [
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
]


# =============================================================================
# PREPARE BACKTEST DATASET
# =============================================================================

def prepare_backtest_dataset(
    ticker: str,
    period_selected: int,
) -> pd.DataFrame:
    """
    Load historical stock data and generate
    the feature dataset for backtesting.

    Unlike future forecasting, historical
    backtesting requires known target values.

    Returns
    -------
    pd.DataFrame
        Historical features and target.
    """

    # VALIDATE CONFIGURATION
    if not ticker or not ticker.strip():
        raise ValueError("TICKER CANNOT BE EMPTY")

    if period_selected < 1:
        raise ValueError("PERIOD MUST BE AT LEAST ONE YEAR")

    # LOAD HISTORICAL STOCK DATA
    df = load_stock_data(
        ticker=ticker
    )

    if df.empty:
        raise ValueError("HISTORICAL STOCK DATA CANNOT BE EMPTY")

    # SORT DATA CHRONOLOGICALLY
    df = (
        df.sort_values("date")
        .reset_index(drop=True)
    )

    # SELECT HISTORICAL PERIOD
    end_date = df["date"].max()

    start_date = (
        end_date
        - pd.DateOffset(
            years=period_selected
        )
    )

    df = (
        df.loc[
            df["date"] >= start_date
        ]
        .copy()
        .reset_index(drop=True)
    )

    # GENERATE HISTORICAL FEATURES AND TARGET
    feature_df = building_features(
        df,
        for_prediction=False,
    )

    if feature_df.empty:
        raise ValueError(
            "BACKTEST FEATURE DATASET CANNOT BE EMPTY"
        )

    # VERIFY REQUIRED COLUMNS
    required_columns = {
        "date",
        "next_day_return",
    }

    missing_columns = (
        required_columns
        - set(feature_df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"MISSING BACKTEST COLUMNS: {missing_columns}"
        )

    # ENSURE CHRONOLOGICAL ORDER
    feature_df = (
        feature_df.sort_values("date")
        .reset_index(drop=True)
    )

    if feature_df["date"].duplicated().any():
        raise ValueError(
            "BACKTEST OBSERVATION DATES MUST BE UNIQUE"
        )

    return feature_df


# =============================================================================
# GENERATE OUT-OF-SAMPLE HISTORICAL PREDICTIONS
# =============================================================================

def generate_historical_predictions(
    feature_df: pd.DataFrame,
    trained_model,
    initial_train_size: float,
    retrain_every: int,
) -> pd.DataFrame:
    """
    Generate chronological historical predictions
    using an expanding training window.

    A fresh estimator is fitted for each block
    of future observations.

    Parameters
    ----------
    feature_df: pd.DataFrame
        Historical engineered features and target.

    trained_model: object
        Existing fitted estimator used as a
        hyperparameter configuration template.

    initial_train_size: float
        Initial proportion reserved for training.

    retrain_every: int
        Number of test observations predicted
        before fitting a new estimator.

    Returns
    -------
    pd.DataFrame
        Historical predictions aligned with
        their realized next-day returns.
    """

    # VALIDATE CONFIGURATION
    if not 0 < initial_train_size < 1:
        raise ValueError(
            "INITIAL TRAIN SIZE MUST BE BETWEEN ZERO AND ONE"
        )

    if retrain_every < 1:
        raise ValueError(
            "RETRAIN_EVERY MUST BE POSITIVE"
        )

    if feature_df.empty:
        raise ValueError(
            "FEATURE DATASET CANNOT BE EMPTY"
        )

    # SORT CHRONOLOGICALLY
    feature_df = (
        feature_df.sort_values("date")
        .reset_index(drop=True)
    )

    # EXTRACT FEATURES AND TARGET
    X, y = (
        splitting_df_into_features_target(
            feature_df
        )
    )

    # PRESERVE THE FEATURE NAMES AND ORDER USED BY THE TRAINED MODEL
    if hasattr(trained_model, "feature_names_in_"):

        expected_features = list(
            trained_model.feature_names_in_
        )

        missing_features = [
            feature
            for feature in expected_features
            if feature not in X.columns
        ]

        if missing_features:
            raise ValueError(
                "MISSING MODEL FEATURES: "
                f"{missing_features}"
            )

        X = X[expected_features]

    if hasattr(trained_model, "n_features_in_"):

        if X.shape[1] != trained_model.n_features_in_:
            raise ValueError(
                "BACKTEST FEATURE COUNT DOES NOT MATCH THE TRAINED MODEL"
            )

    # VERIFY NUMERICAL DATA
    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "BACKTEST FEATURES CONTAIN INVALID VALUES"
        )

    if not np.isfinite(
        y.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "BACKTEST TARGET CONTAINS INVALID VALUES"
        )

    # DEFINE THE INITIAL TRAINING BOUNDARY
    number_of_observations = len(X)

    initial_train_end = int(
        number_of_observations
        * initial_train_size
    )

    if initial_train_end < 20:
        raise ValueError(
            "INITIAL TRAINING DATASET IS TOO SMALL"
        )

    if initial_train_end >= number_of_observations:
        raise ValueError(
            "NO OBSERVATIONS AVAILABLE FOR BACKTESTING"
        )

    # STORE HISTORICAL PREDICTIONS
    prediction_results = []

    # -------------------------------------------------------------------------
    # EXPANDING-WINDOW EVALUATION
    # -------------------------------------------------------------------------

    for test_start in range(
        initial_train_end,
        number_of_observations,
        retrain_every,
    ):

        test_end = min(
            test_start + retrain_every,
            number_of_observations,
        )

        # EXCLUDE THE MOST RECENT TRAINING LABEL TO MAINTAIN A ONE-OBSERVATION GAP
        train_end = test_start - 1

        X_train = X.iloc[
            :train_end
        ]

        y_train = y.iloc[
            :train_end
        ]

        X_test = X.iloc[
            test_start:test_end
        ]

        y_test = y.iloc[
            test_start:test_end
        ]

        # CREATE FRESH UNFITTED MODEL
        model = clone(
            trained_model
        )

        # TRAIN USING EARLIER OBSERVATIONS ONLY
        model.fit(
            X_train,
            y_train,
        )

        # GENERATE OUT-OF-SAMPLE PREDICTIONS
        predictions = np.asarray(
            model.predict(X_test)
        ).reshape(-1)

        if len(predictions) != len(X_test):
            raise ValueError("PREDICTION COUNT DOES NOT MATCH TEST OBSERVATIONS")

        if not np.isfinite(predictions).all():
            raise ValueError("MODEL GENERATED INVALID PREDICTIONS")

        # BUILD PREDICTION RESULTS
        results_df = pd.DataFrame(
            {
                "date": feature_df["date"]
                    .iloc[test_start:test_end]
                    .to_numpy(),

                "predicted_return": predictions,

                "next_day_return": y_test.to_numpy(),

                "training_observations": len(X_train),

                "training_end_date": feature_df["date"]
                    .iloc[train_end - 1],
            }
        )

        prediction_results.append(results_df)

    # -------------------------------------------------------------------------
    # COMBINE HISTORICAL PREDICTIONS
    # -------------------------------------------------------------------------
    predictions_df = pd.concat(
        prediction_results,
        ignore_index=True,
    )

    predictions_df = (
        predictions_df.sort_values("date")
        .reset_index(drop=True)
    )

    return predictions_df


# =============================================================================
# RUN COMPLETE BACKTESTING PIPELINE
# =============================================================================
def run_backtest_pipeline(
    ticker: str,
    model_name: str,
    version: str,
    period_selected: int = 10,
    initial_train_size: float = 0.80,
    retrain_every: int = 20,
    transaction_cost: float = 0.001,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> dict:
    """
    Execute the historical forecasting and financial evaluation pipeline

    Returns
    -------
    dict
        Historical predictions,
        backtesting results,
        financial metrics,
        forecasting diagnostics,
        and evaluation metadata.
    """

    # STANDARDIZE CONFIGURATION
    ticker = ticker.strip().upper()

    model_name = model_name.strip().lower()

    version = version.strip()

    # VALIDATE MODEL CONFIGURATION
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"UNSUPPORTED MODEL: {model_name}"
        )

    if not version:
        raise ValueError(
            "MODEL VERSION CANNOT BE EMPTY"
        )

    if periods_per_year < 1:
        raise ValueError(
            "PERIODS_PER_YEAR MUST BE POSITIVE"
        )

    # -------------------------------------------------------------------------
    # STEP 1: PREPARE HISTORICAL DATASET
    # -------------------------------------------------------------------------
    feature_df = prepare_backtest_dataset(
        ticker=ticker,
        period_selected=period_selected,
    )

    # -------------------------------------------------------------------------
    # STEP 2: LOAD TRAINED MODEL CONFIGURATION
    # -------------------------------------------------------------------------
    trained_model = load_trained_model(
        model_name=model_name,
        version=version,
        ticker=ticker,
    )

    # -------------------------------------------------------------------------
    # STEP 3: GENERATE HISTORICAL PREDICTIONS
    # -------------------------------------------------------------------------
    predictions_df = generate_historical_predictions(
        feature_df=feature_df,
        trained_model=trained_model,
        initial_train_size=initial_train_size,
        retrain_every=retrain_every,
    )

    # -------------------------------------------------------------------------
    # STEP 4: EXECUTE ECONOMIC BACKTEST
    # -------------------------------------------------------------------------
    backtest_df = run_backtest(
        predictions_df=predictions_df,
        transaction_cost=transaction_cost,
    )

    # -------------------------------------------------------------------------
    # STEP 5: CALCULATE FINANCIAL PERFORMANCE
    # -------------------------------------------------------------------------
    performance_df = compare_backtest_performance(
        backtest_df=backtest_df,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )

    # -------------------------------------------------------------------------
    # STEP 6: CALCULATE FORECASTING DIAGNOSTICS
    # -------------------------------------------------------------------------
    diagnostics = calculate_backtest_diagnostics(
        backtest_df=backtest_df,
    )

    # -------------------------------------------------------------------------
    # STEP 7: PREPARE METADATA
    # -------------------------------------------------------------------------
    metadata = {
        "ticker": ticker,
        "model": model_name,
        "version": version,
        "historical_period_years": period_selected,
        "initial_train_size": initial_train_size,
        "retrain_every": retrain_every,
        "transaction_cost": transaction_cost,
        "risk_free_rate": risk_free_rate,
        "periods_per_year": periods_per_year,
        "first_backtest_date": pd.Timestamp(
            predictions_df["date"].iloc[0]
        ).strftime("%Y-%m-%d"),
        "last_backtest_date": pd.Timestamp(
            predictions_df["date"].iloc[-1]
        ).strftime("%Y-%m-%d"),
        "number_of_predictions": len(predictions_df),
        "evaluation_method": "expanding_window",
        "prediction_horizon": "next_trading_session",
    }

    # -------------------------------------------------------------------------
    # STEP 8: RETURN RESULTS
    # -------------------------------------------------------------------------
    return {
        "predictions": predictions_df,
        "backtest": backtest_df,
        "performance": performance_df,
        "diagnostics": diagnostics,
        "metadata": metadata,
    }