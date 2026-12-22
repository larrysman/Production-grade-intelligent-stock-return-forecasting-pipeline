# STAGE 8.2 ==================== FORECAST PIPELINE ===================== #

"""
STOCK RETURN FORECASTING PIPELINE

OBJECTIVE

The forecasting pipeline will perform seven operations:
- Load historical stock data
- Select the historical analysis period
- Generate predictive features without requiring the future target
- Extract the latest valid observation
- Load the ticker-specific champion model
- Generate the next-session return forecast
- Return a structured forecasting result and direction interpretation

Supported models:
- Random Forest
- XGBoost
- LightGBM
- CatBoost

The pipeline uses an existing trained model and no model training or optimization is performed.
"""

# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================
import numpy as np
import pandas as pd

from stock_forecast_project.data_loader import (load_stock_data)
from stock_forecast_project.feature_eng_pipeline import (building_features)
from stock_forecast_project.model_utils import (load_trained_model)
from stock_forecast_project.forecasting import (
    generate_return_forecast,
    interpret_forecast_direction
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
# PREPARE FORECASTING DATASET
# =============================================================================
def prepare_forecast_dataset(
    ticker: str,
    period_selected: int
) -> pd.DataFrame:
    """
    LOAD HISTORICAL STOCK DATA AND GENERATE THE FEATURES REQUIRED FOR FORECASTING

    Unlike training, the forecasting dataset
    does not require next_day_return.
    """

    # VALIDATE CONFIGURATION
    if not ticker or not ticker.strip():
        raise ValueError("TICKER CANNOT BE EMPTY")

    if period_selected < 1:
        raise ValueError("PERIOD MUST BE AT LEAST ONE YEAR")

    # LOAD HISTORICAL STOCK DATA
    df = load_stock_data(ticker=ticker)

    if df.empty:
        raise ValueError("HISTORICAL STOCK DATA CANNOT BE EMPTY")

    # SORT DATA CHRONOLOGICALLY
    df = (df.sort_values("date").reset_index(drop=True))

    # SELECT HISTORICAL ANALYSIS PERIOD
    END_DATE = df["date"].max()

    START_DATE = (END_DATE - pd.DateOffset(years=period_selected))

    df = (df.loc[df["date"] >= START_DATE]
        .copy()
        .reset_index(drop=True)
    )

    # GENERATE PREDICTIVE FEATURES
    feature_df = building_features(df, for_prediction=True)

    if pd.Timestamp(feature_df["date"].max()) != pd.Timestamp(df["date"].max()):
        raise ValueError("THE LATEST OBSERVATION WAS REMOVED DURING FEATURE ENGINEERING. CHECK FOR MISSING OR INVALID FEATURE VALUES")

    if feature_df.empty:
        raise ValueError("NO VALID FORECASTING FEATURES WERE GENERATED")

    return feature_df


# =============================================================================
# EXTRACT LATEST FORECAST OBSERVATION
# =============================================================================
def get_latest_forecast_features(
    feature_df: pd.DataFrame,
    trained_model
):
    """
    Extract the latest observation and select the exact features expected by the trained model

    Returns
    -------
    X_latest: pd.DataFrame
        Latest predictive features

    observation_date: pd.Timestamp
        Date of the latest observation
    """

    if feature_df.empty:
        raise ValueError("FEATURE DATASET CANNOT BE EMPTY")

    # GET LATEST OBSERVATION
    latest_row = (
        feature_df
        .sort_values("date")
        .tail(1)
        .copy()
    )

    observation_date = latest_row["date"].iloc[0]

    # REMOVE NON-PREDICTIVE COLUMNS
    non_feature_columns = ["date", "next_day_return"]

    X_latest = latest_row.drop(columns=non_feature_columns, errors="ignore")

    # MATCH THE MODEL'S TRAINING FEATURE ORDER
    if hasattr(trained_model, "feature_names_in_"):

        expected_features = list(trained_model.feature_names_in_)

        missing_features = [
            feature
            for feature in expected_features
            if feature not in X_latest.columns
        ]

        if missing_features:
            raise ValueError(
                "MISSING REQUIRED FORECAST FEATURES: "
                f"{missing_features}"
            )

        X_latest = X_latest[expected_features]

    # VALIDATE FORECAST FEATURE VALUES
    if X_latest.isna().any().any():
        raise ValueError("LATEST FORECAST FEATURES CONTAIN MISSING VALUES")

    if not np.isfinite(X_latest.to_numpy(dtype=float)).all():
        raise ValueError("LATEST FORECAST FEATURES CONTAIN INVALID VALUES")

    return (X_latest.reset_index(drop=True), observation_date)


# =============================================================================
# RUN FORECASTING PIPELINE
# =============================================================================

def run_forecast_pipeline(
    ticker: str,
    model_name: str,
    version: str,
    period_selected: int,
) -> dict:
    """
    EXECUTE THE COMPLETE FORECASTING PIPELINE

    Returns
    -------
    dict
        Forecasting result and metadata
    """

    # STANDARDIZE CONFIGURATION
    ticker = ticker.strip().upper()
    model_name = model_name.strip().lower()
    version = version.strip()

    # VALIDATE MODEL
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"UNSUPPORTED MODEL: {model_name}")

    if not version:
        raise ValueError("MODEL VERSION CANNOT BE EMPTY")

    # -------------------------------------------------------------------------
    # STEP 1: PREPARE FORECAST DATASET
    # -------------------------------------------------------------------------

    feature_df = prepare_forecast_dataset(
        ticker=ticker,
        period_selected=period_selected
    )

    # -------------------------------------------------------------------------
    # STEP 2: LOAD TRAINED MODEL
    # -------------------------------------------------------------------------
    trained_model = load_trained_model(
        model_name=model_name,
        version=version,
        ticker=ticker,
    )

    # -------------------------------------------------------------------------
    # STEP 3: EXTRACT LATEST FORECAST FEATURES
    # -------------------------------------------------------------------------
    X_latest, observation_date = (
        get_latest_forecast_features(
            feature_df=feature_df,
            trained_model=trained_model,
        )
    )

    # -------------------------------------------------------------------------
    # STEP 4: GENERATE RETURN FORECAST
    # -------------------------------------------------------------------------
    predicted_return = generate_return_forecast(
        trained_model=trained_model,
        X_latest=X_latest
    )

    # -------------------------------------------------------------------------
    # STEP 5: INTERPRET FORECAST DIRECTION
    # -------------------------------------------------------------------------
    forecast_direction = interpret_forecast_direction(
        predicted_return=predicted_return
    )

    # -------------------------------------------------------------------------
    # STEP 6: PREPARE FORECAST RESULT
    # -------------------------------------------------------------------------
    # forecast_result = {
    #     "ticker": ticker,
    #     "model": model_name,
    #     "version": version,
    #     "observation_date": pd.Timestamp(observation_date).strftime("%Y-%m-%d"),
    #     "predicted_return": predicted_return,
    #     "predicted_return_pct": f"{predicted_return * 100:.3f}%",
    #     "forecast_direction": forecast_direction,
    #     "forecast_horizon": "next_trading_session",
    #     "number_of_features": X_latest.shape[1],
    # }

    forecast_result = {
            "ticker": ticker,
            "model": model_name,
            "version": version,
            "observation_date": pd.Timestamp(observation_date).strftime("%Y-%m-%d"),
            "predicted_return": float(predicted_return),
            "predicted_return_pct": float(predicted_return * 100),
            "forecast_direction": forecast_direction,
            "forecast_horizon": "next_trading_session",
            "number_of_features": X_latest.shape[1],
        }

    return forecast_result

