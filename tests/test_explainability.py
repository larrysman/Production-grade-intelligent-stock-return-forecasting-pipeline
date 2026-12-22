# ======================= TEST FOR EXPLAINABILITY PIPELINE ====================== #

"""
Testing Objective

The goal is not to perform extensive model training or explanation analysis.

We simply want to verify the following workflow:

Built-in feature importance works.
Permutation importance works.
Feature importance comparison works.
SHAP explainer creation works.
SHAP explanations are generated.
Global SHAP importance is calculated.
Local SHAP explanations are extracted.


To run on the terminal: pytest tests/test_explainability.py -v or pytest tests/test_explainability.py -k shap -v
"""


"""
STAGE 07 - TEST MODEL EXPLAINABILITY PIPELINE

THE GOAL IS TO TEST:

Feature Dataset
    ↓
Trained Model
    ↓
Built-in Feature Importance
    ↓
Permutation Importance
    ↓
Feature Importance Comparison
    ↓
SHAP Explainer
    ↓
SHAP Explanations
    ↓
Global SHAP Importance
    ↓
Local SHAP Explanation

ALL WORKS CORRECTLY.

The goal is not to perform extensive model training.

A small Random Forest model will be trained
using the existing stock forecasting dataset.
"""

# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================

from functools import lru_cache

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

from stock_forecast_project.data_loader import (
    load_stock_data,
)

from stock_forecast_project.feature_eng_pipeline import (
    building_features,
)

from stock_forecast_project.model_utils import (
    splitting_df_into_features_target,
    time_series_train_test_split,
)

from stock_forecast_project.feature_importance import (
    get_builtin_feature_importance,
    get_permutation_feature_importance,
    compare_feature_importance,
)

from stock_forecast_project.explainability import (
    create_shap_explainer,
    generate_shap_explanations,
    calculate_global_shap_importance,
    get_local_shap_explanation,
)


# =============================================================================
# TEST CONFIGURATION
# =============================================================================

TEST_TICKER = "MSFT"

PERIOD_SELECTED = 10

TRAIN_SIZE = 0.80

TRAIN_SAMPLE_SIZE = 250

TEST_SAMPLE_SIZE = 40

SHAP_SAMPLE_SIZE = 20

RANDOM_STATE = 42


# =============================================================================
# DATASET PREPARATION
# =============================================================================

@lru_cache(maxsize=1)
def get_feature_dataset():
    """
    Load stock data and generate
    the engineered features.
    """

    df = load_stock_data(
        ticker=TEST_TICKER
    )

    df = (
        df.sort_values("date")
        .reset_index(drop=True)
    )

    end_date = df["date"].max()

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

    return building_features(df)


# =============================================================================
# PREPARE TRAINING AND TEST DATA
# =============================================================================

@lru_cache(maxsize=1)
def get_training_test_data():
    """
    Prepare small chronological
    training and testing datasets.
    """

    feature_df = get_feature_dataset()

    train_df, test_df = (
        time_series_train_test_split(
            feature_df,
            train_size=TRAIN_SIZE,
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

    # SMALL TRAINING SAMPLE

    X_train = X_train.head(
        TRAIN_SAMPLE_SIZE
    )

    y_train = y_train.head(
        TRAIN_SAMPLE_SIZE
    )

    # SMALL TEST SAMPLE

    X_test = X_test.head(
        TEST_SAMPLE_SIZE
    )

    y_test = y_test.head(
        TEST_SAMPLE_SIZE
    )

    return (
        X_train,
        y_train,
        X_test,
        y_test,
    )


# =============================================================================
# TRAIN A SMALL TEST MODEL
# =============================================================================

@lru_cache(maxsize=1)
def get_test_model():
    """
    Train a lightweight Random Forest
    for testing explainability functions.

    This model is not saved.
    """

    (
        X_train,
        y_train,
        X_test,
        y_test,
    ) = get_training_test_data()

    model = RandomForestRegressor(
        n_estimators=20,
        max_depth=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    model.fit(
        X_train,
        y_train,
    )

    return model


# =============================================================================
# TEST BUILT-IN FEATURE IMPORTANCE
# =============================================================================

# TEST 01
def test_builtin_feature_importance():

    model = get_test_model()

    _, _, X_test, _ = (
        get_training_test_data()
    )

    importance_df = (
        get_builtin_feature_importance(
            trained_model=model,
            features_df=X_test,
        )
    )

    assert isinstance(
        importance_df,
        pd.DataFrame,
    )

    assert not importance_df.empty

    assert "feature" in importance_df.columns

    assert "importance" in importance_df.columns

    assert len(importance_df) == X_test.shape[1]


# =============================================================================
# TEST PERMUTATION FEATURE IMPORTANCE
# =============================================================================

# TEST 02
def test_permutation_feature_importance():

    model = get_test_model()

    _, _, X_test, y_test = (
        get_training_test_data()
    )

    importance_df = (
        get_permutation_feature_importance(
            trained_model=model,
            features_df=X_test,
            target=y_test,
            n_repeats=2,
            scoring="neg_root_mean_squared_error",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    )

    assert isinstance(
        importance_df,
        pd.DataFrame,
    )

    assert not importance_df.empty

    assert "importance_mean" in importance_df.columns

    assert "importance_std" in importance_df.columns

    assert len(importance_df) == X_test.shape[1]


# =============================================================================
# TEST FEATURE IMPORTANCE COMPARISON
# =============================================================================

# TEST 03
def test_compare_feature_importance():

    model = get_test_model()

    _, _, X_test, y_test = (
        get_training_test_data()
    )

    builtin_df = (
        get_builtin_feature_importance(
            trained_model=model,
            features_df=X_test,
        )
    )

    permutation_df = (
        get_permutation_feature_importance(
            trained_model=model,
            features_df=X_test,
            target=y_test,
            n_repeats=2,
            scoring="neg_root_mean_squared_error",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    )

    comparison_df = (
        compare_feature_importance(
            builtin_importance_df=builtin_df,
            permutation_importance_df=permutation_df,
        )
    )

    assert isinstance(
        comparison_df,
        pd.DataFrame,
    )

    assert not comparison_df.empty

    assert "builtin_rank" in comparison_df.columns

    assert "permutation_rank" in comparison_df.columns

    assert len(comparison_df) == X_test.shape[1]


# =============================================================================
# TEST SHAP EXPLAINER CREATION
# =============================================================================

# TEST 04
def test_create_shap_explainer():

    model = get_test_model()

    explainer = create_shap_explainer(
        trained_model=model
    )

    assert explainer is not None

    assert callable(explainer)


# =============================================================================
# PREPARE SHAP TEST EXPLANATIONS
# =============================================================================

@lru_cache(maxsize=1)
def get_test_shap_explanations():
    """
    Generate SHAP explanations
    once for the test functions.
    """

    model = get_test_model()

    _, _, X_test, _ = (
        get_training_test_data()
    )

    X_shap = X_test.head(
        SHAP_SAMPLE_SIZE
    )

    shap_explanations = (
        generate_shap_explanations(
            trained_model=model,
            features_df=X_shap,
        )
    )

    return shap_explanations


# =============================================================================
# TEST SHAP EXPLANATIONS
# =============================================================================

# TEST 05
def test_generate_shap_explanations():

    shap_explanations = (
        get_test_shap_explanations()
    )

    assert shap_explanations is not None

    assert len(shap_explanations) == SHAP_SAMPLE_SIZE

    assert np.asarray(
        shap_explanations.values
    ).ndim == 2


# =============================================================================
# TEST GLOBAL SHAP FEATURE IMPORTANCE
# =============================================================================

# TEST 06
def test_global_shap_importance():

    shap_explanations = (
        get_test_shap_explanations()
    )

    _, _, X_test, _ = (
        get_training_test_data()
    )

    importance_df = (
        calculate_global_shap_importance(
            shap_explanations=shap_explanations,
            feature_names=X_test.columns.tolist(),
        )
    )

    assert isinstance(
        importance_df,
        pd.DataFrame,
    )

    assert not importance_df.empty

    assert "feature" in importance_df.columns

    assert "mean_abs_shap" in importance_df.columns

    assert len(importance_df) == X_test.shape[1]


# =============================================================================
# TEST LOCAL SHAP EXPLANATION
# =============================================================================

# TEST 07
def test_local_shap_explanation():

    shap_explanations = (
        get_test_shap_explanations()
    )

    local_explanation = (
        get_local_shap_explanation(
            shap_explanations=shap_explanations,
            observation_index=0,
        )
    )

    assert local_explanation is not None

    assert (
        len(local_explanation.values)
        == shap_explanations.values.shape[1]
    )


# =============================================================================
# TEST SHAP VALUES ARE FINITE
# =============================================================================

# TEST 08
def test_shap_values_are_finite():

    shap_explanations = (
        get_test_shap_explanations()
    )

    shap_values = np.asarray(
        shap_explanations.values
    )

    assert np.isfinite(
        shap_values
    ).all()


# =============================================================================
# TEST SHAP FEATURE DIMENSIONS
# =============================================================================

# TEST 09
def test_shap_feature_dimensions():

    shap_explanations = (
        get_test_shap_explanations()
    )

    _, _, X_test, _ = (
        get_training_test_data()
    )

    shap_values = np.asarray(
        shap_explanations.values
    )

    assert (
        shap_values.shape[0]
        == SHAP_SAMPLE_SIZE
    )

    assert (
        shap_values.shape[1]
        == X_test.shape[1]
    )