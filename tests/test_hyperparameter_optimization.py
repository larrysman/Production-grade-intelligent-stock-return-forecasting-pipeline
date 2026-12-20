# ============================ TESTING THE HYPERPARAMETER OPTIMIZATION PIPELINE ====================================== #

"""
THE GOAL IS NOT TO FULLY OPTIMIZE EVERY MODEL DURING TESTING BUT THE GOAL IS TO TEST:

Search Space
    ↓
Model Registry
    ↓
Estimator Creation
    ↓
Optimization Pipeline
    ↓
Best Parameters
    ↓
Best Estimator
    ↓
Search Results

ALL WORKS CORRECTLY...


TEST HYPERPARAMETER OPTIMIZATION PIPELINE
"""

# IMPORT LIBRARIES AND DEPENDENCIES

import pandas as pd
from stock_forecast_project.data_loader import (load_stock_data)
from stock_forecast_project.feature_eng_pipeline import (building_features)
from stock_forecast_project.model_utils import (
    splitting_df_into_features_target,
    time_series_train_test_split
)
from stock_forecast_project.search_hyperparameters import (SEARCH_SPACES)
from stock_forecast_project.objective_for_hyperparameters import (
    get_search_hyperparameters,
    get_model_builder,
    create_estimator,
    get_optimization_objects
)
from stock_forecast_project.optimizer_pipeline import (
    optimize_model,
    get_best_estimator,
    get_best_parameters,
    get_best_score,
    get_optimization_summary,
    get_search_results
)
from stock_forecast_project.optimization_config import (
    TEST_RANDOM_SEARCH_CONFIG,
)


# TEST CONFIGURATION
TEST_TICKER = "MSFT"
PERIOD_SELECTED = 10
TRAINING_SIZE = 0.8
TEST_MODEL = "random_forest"


# DATASET FIXTURE & PREPARATION
def get_feature_dataset():

    df = load_stock_data(
        ticker=TEST_TICKER
    )

    end_date = (
        df["date"]
        .max()
    )

    start_date = (
        end_date
        - pd.DateOffset(
            years=PERIOD_SELECTED
        )
    )

    df = (
        df.loc[
            df["date"] >= start_date
        ]
        .copy()
        .reset_index(drop=True)
    )

    return (building_features(df))


# OPTIMIZATION DATASET
"""FOR FAST RUNTIME, A SMALL SAMPLE WAS TAKEN"""

def get_training_data():

    feature_df = (
        get_feature_dataset()
    )

    train_df, _ = (
        time_series_train_test_split(
            feature_df,
            train_size=TRAINING_SIZE
        )
    )

    X_train, y_train = (
        splitting_df_into_features_target(
            train_df
        )
    )

    X_train = (
        X_train
        .head(250)
    )

    y_train = (
        y_train
        .head(250)
    )

    return (X_train, y_train)


# ===========================================================================
# TESTS FOR SEARCH HYPERPARAMETER SPACE
# ===========================================================================

# TEST 01
def test_search_hyperparameters_spaces_exist():

    supported_models = ["random_forest", "xgboost", "lightgbm", "catboost"]

    for model_name in supported_models:

        assert (model_name in SEARCH_SPACES)


# TEST 02
def test_search_hyperparameters_space_not_empty():

    for search_space in (
        SEARCH_SPACES.values()
    ):

        assert (
            len(search_space)
            > 0
        )


# ============================================================================
# TESTS OBJECTIVE FOR HYPERPARAMETERS
# ============================================================================

# TEST 03
def test_get_search_space():

    search_space = (get_search_hyperparameters(TEST_MODEL))

    assert isinstance(search_space, dict)


# TEST 04
def test_get_model_builder():

    builder = (
        get_model_builder(
            TEST_MODEL
        )
    )

    assert callable(
        builder
    )

# TEST 05
def test_create_estimator():

    estimator = (
        create_estimator(
            TEST_MODEL
        )
    )

    assert estimator is not None

# TEST 06
def test_get_optimization_objects():

    estimator, search_space = (
        get_optimization_objects(
            TEST_MODEL
        )
    )

    assert estimator is not None

    assert isinstance(search_space, dict)


# ==================================================================================
# OPTIMIZATION TEST
# ==================================================================================

"""
TO AVOID LONG RUNTIMES, I PERFORM A MINIMAL SEARCH
"""
# TEST 07
def test_optimize_model():

    X_train, y_train = (
        get_training_data()
    )

    optimizer = (
        optimize_model(
            model_name=TEST_MODEL,
            X_train=X_train,
            y_train=y_train,
            optimization_config=TEST_RANDOM_SEARCH_CONFIG
        )
    )

    assert (optimizer is not None)


# ===================================================================================
# BEST ESTIMATOR
# ===================================================================================
# TEST 08
def test_best_estimator():

    X_train, y_train = (
        get_training_data()
    )

    optimizer = (
        optimize_model(
            model_name=TEST_MODEL,
            X_train=X_train,
            y_train=y_train,
            optimization_config=TEST_RANDOM_SEARCH_CONFIG
        )
    )

    estimator = (
        get_best_estimator(
            optimizer
        )
    )

    assert estimator is not None


# BEST PARAMETERS
# TEST 09
def test_best_parameters():

    X_train, y_train = (
        get_training_data()
    )

    optimizer = (
        optimize_model(
            model_name=TEST_MODEL,
            X_train=X_train,
            y_train=y_train,
            optimization_config=TEST_RANDOM_SEARCH_CONFIG
        )
    )

    params = (
        get_best_parameters(
            optimizer
        )
    )

    assert isinstance(params, dict)


# BEST SCORE
# TEST 10
def test_best_score():

    X_train, y_train = (
        get_training_data()
    )

    optimizer = (
        optimize_model(
            model_name=TEST_MODEL,
            X_train=X_train,
            y_train=y_train,
            optimization_config=TEST_RANDOM_SEARCH_CONFIG
        )
    )

    score = (
        get_best_score(
            optimizer
        )
    )

    assert isinstance(score, float)


# SEARCH RESULTS
# TEST 11
def test_search_results():

    X_train, y_train = (
        get_training_data()
    )

    optimizer = (
        optimize_model(
            model_name=TEST_MODEL,
            X_train=X_train,
            y_train=y_train,
            optimization_config=TEST_RANDOM_SEARCH_CONFIG
        )
    )

    results_df = (
        get_search_results(
            optimizer
        )
    )

    assert isinstance(
        results_df,
        pd.DataFrame,
    )

    assert (not results_df.empty)
