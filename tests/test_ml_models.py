# =============== TEST MACHINE LEARNING MODELS FOR STOCK FORECASTING ===============
"""
TO VERIFY THE FOLLOWING PIPELINE STEPS WORKS CORRECTLY:
- DATASET
- FEATURE SPLIT AND ENGINEERING
- TRAIN-TEST SPLIT
- MODEL TRAINING
- MODEL PREDICTION
- MODEL EVALUATION
- SERIALIZATION - SAVING THE TRAINED MODEL
- LOADING THE SERIALIZED MODEL
- SAVING THE MODEL METRICS

run from the terminal: pytest tests/test_ml_models.py -v or pytest or pytest -v
"""

# IMPORT LIBRARIES AND DEPENDENCY
import pandas as pd
from stock_forecast_project.data_loader import (load_stock_data)
from stock_forecast_project.feature_eng_pipeline import (building_features)
from stock_forecast_project.random_forest import (
    training_random_forest_model,
    prediction_with_random_forest_model
)
from stock_forecast_project.metrics import (calculate_metrics)
from stock_forecast_project.model_utils import (
    splitting_df_into_features_target,
    time_series_train_test_split,
    save_trained_model,
    load_trained_model,
    save_model_metrics
)

# CONFIGURATION FOR TESTING
TEST_TICKER = "META"
SELECTED_PERIOD = 10


# =============================================================================
# TEST DATASET
# =============================================================================

def get_feature_dataset():

    df = load_stock_data(
        ticker=TEST_TICKER,
    )
    end_date = df[
        "date"
    ].max()

    start_date = (
        end_date
        - pd.DateOffset(
            years=SELECTED_PERIOD
        )
    )

    df = (
        df.loc[
            df["date"] >= start_date
        ]
        .copy()
        .reset_index(drop=True)
    )

    features_df = (
        building_features(df)
    )

    return features_df


# =============================================================================
# FEATURE SPLIT
# =============================================================================

def test_feature_target_split():

    features_df = (
        get_feature_dataset()
    )

    X, y = (
        splitting_df_into_features_target(
            features_df
        )
    )

    assert len(X) == len(y)


def test_feature_matrix_exists():

    features_df = (
        get_feature_dataset()
    )

    X, _ = (
        splitting_df_into_features_target(
            features_df
        )
    )

    assert not X.empty


def test_target_exists():

    features_df = (
        get_feature_dataset()
    )

    _, y = (
        splitting_df_into_features_target(
            features_df
        )
    )

    assert not y.empty


# =============================================================================
# TRAIN / TEST SPLIT
# =============================================================================

def test_time_series_split():

    features_df = (
        get_feature_dataset()
    )

    train_df, test_df = (
        time_series_train_test_split(
            features_df
        )
    )

    assert len(train_df) > 0

    assert len(test_df) > 0


# =============================================================================
# RANDOM FOREST TRAINING
# =============================================================================

def test_random_forest_training():

    features_df = (
        get_feature_dataset()
    )

    train_df, _ = (
        time_series_train_test_split(
            features_df
        )
    )

    X_train, y_train = (
        splitting_df_into_features_target(
            train_df
        )
    )

    model = (
        training_random_forest_model(
            X_train,
            y_train,
        )
    )

    assert model is not None


# =============================================================================
# PREDICTIONS
# =============================================================================

def test_random_forest_prediction():

    features_df = (
        get_feature_dataset()
    )

    train_df, test_df = (
        time_series_train_test_split(
            features_df
        )
    )

    X_train, y_train = (
        splitting_df_into_features_target(
            train_df
        )
    )

    X_test, _ = (
        splitting_df_into_features_target(
            test_df
        )
    )

    model = (
        training_random_forest_model(
            X_train,
            y_train
        )
    )

    predictions = (
        prediction_with_random_forest_model(
            model,
            X_test
        )
    )

    assert (
        len(predictions)
        ==
        len(X_test)
    )


# =============================================================================
# MODEL METRICS
# =============================================================================

def test_metrics_generation():

    features_df = (
        get_feature_dataset()
    )

    train_df, test_df = (
        time_series_train_test_split(
            features_df
        )
    )

    X_train, y_train = (
        splitting_df_into_features_target(
            train_df
        )
    )

    X_test, y_test = (
        splitting_df_into_features_target(
            test_df
        )
    )

    model = (
        training_random_forest_model(
            X_train,
            y_train
        )
    )

    predictions = (
        prediction_with_random_forest_model(
            model,
            X_test
        )
    )

    metrics = (
        calculate_metrics(
            y_test,
            predictions
        )
    )

    expected_keys = {
        "mae",
        "rmse",
        "r2",
        "direction_accuracy",
    }

    assert expected_keys.issubset(
        metrics.keys()
    )


# =============================================================================
# MODEL SERIALIZATION - SAVING AND LOADING
# =============================================================================

def test_save_and_load_model():

    features_df = (
        get_feature_dataset()
    )

    train_df, _ = (
        time_series_train_test_split(
            features_df
        )
    )

    X_train, y_train = (
        splitting_df_into_features_target(
            train_df
        )
    )

    model = (
        training_random_forest_model(
            X_train,
            y_train,
        )
    )

    model_path = save_trained_model(
        model=model,
        model_name="random_forest",
        ticker="MSFT",
        version="pytest"
    )

    assert model_path.exists()

    loaded_model = load_trained_model(
        model_name="random_forest",
        ticker="MSFT",
        version="pytest"
    )

    assert loaded_model is not None


# =============================================================================
# SAVE MODEL METRICS
# =============================================================================

def test_save_model_metrics():

    features_df = (
        get_feature_dataset()
    )
    train_df, test_df = (
        time_series_train_test_split(
            features_df
        )
    )
    
    X_train, y_train = (
        splitting_df_into_features_target(
            train_df
        )
    )

    X_test, y_test = (
        splitting_df_into_features_target(
            test_df
        )
    )

    model = (
        training_random_forest_model(
            X_train,
            y_train
        )
    )

    predictions = (
        prediction_with_random_forest_model(
            model,
            X_test
        )
    )

    metrics = (
        calculate_metrics(
            y_test,
            predictions
        )
    )

    metrics_path = (
        save_model_metrics(
            metrics=metrics,
            ticker=TEST_TICKER,
            model_name="random_forest",
            version="pytest"
        )
    )

    assert metrics_path.exists()
    saved_metrics = pd.read_csv(
        metrics_path
    )

    assert not saved_metrics.empty
    assert set(metrics.keys()).issubset(
        saved_metrics.columns
    )