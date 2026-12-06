# =================== LIGHTGBM MODEL TRAINING =================== #

"""
LIGHTGBM MODEL FOR FORECASTING NEXT DAY STOCK RETURNS
THIS PIPELINE IS DESIGNED TO TRAIN A LIGHTGBM MODEL FOR PREDICTING NEXT DAY STOCK RETURNS
"""

# IMPORT LIBRARIES AND DEPENDENCIES
from lightgbm import LGBMRegressor
import pandas as pd

# ========================================================================== #
# ====================== THE MODEL TRAINING FUNCTIONS ====================== #
# ========================================================================== #

# =================== BUILD LIGHTGBM MODEL WITH PARAMETERS ==================== #
def build_lightgbm_model_parameters(
    N_ESTIMATORS: int = 500,
    MAX_DEPTH: int | None = 10,
    LEARNING_RATE: float = 0.05,
    NUM_LEAVES: int = 30,
    SUBSAMPLE: float = 0.8,
    COLSAMPLE_BYTREE: float = 0.8,
    RANDOM_STATE: int = 42,
    N_JOBS: int = -1,
    VERBOSITY: int = -1    
):
    """
    BUILD LIGHTGBM MODEL PARAMETERS

    Parameters
    ----------
    N_ESTIMATORS : int, DEFAULT = 500
    - NUMBER OF BOOSTING ROUNDS (TREES) TO BUILD

    MAX_DEPTH : int | None, DEFAULT = 10
    - MAXIMUM DEPTH OF EACH TREE

    LEARNING_RATE : float, DEFAULT = 0.05
    - LEARNING RATE FOR GRADIENT BOOSTING

    NUM_LEAVES : int, DEFAULT = 30
    - MAXIMUM TREE OF LEAVES

    SUBSAMPLE : float, DEFAULT = 0.8
    - FRACTION OF SAMPLES TO USE FOR TRAINING EACH TREE

    COLSAMPLE_BYTREE : float, DEFAULT = 0.8
    - FRACTION OF COLUMNS TO USE FOR TRAINING EACH TREE

    RANDOM_STATE : int, DEFAULT = 42
    - SEED FOR RANDOM NUMBER GENERATION - USED FOR REPRODUCIBILITY

    N_JOBS : int, DEFAULT = -1
    - NUMBER OF JOBS TO RUN IN PARALLEL

    Returns
    -------
    LIGHTGBMREGRESSOR
    """
    
    # INSTANTIATE LIGHTGBM REGRESSOR MODEL
    model = LGBMRegressor(
        objective="regression",
        metric="rmse",
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        num_leaves=NUM_LEAVES,
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE_BYTREE,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbosity=VERBOSITY
    )

    return model


# ==================== TRAINING FUNCTION ==================== #
def training_lightgbm_model(
    X_train,
    y_train,
    **kwargs
):
    """
    TRAINING LIGHTGBM MODEL

    Parameters
    ----------
    X_train : pd.DataFrame
    y_train : pd.Series

    Return
    ----------
    LGBMREGRESSOR
    """
    trained_model = build_lightgbm_model_parameters(**kwargs)
    trained_model.fit(X_train, y_train)

    return trained_model


# ==================== PREDICTION FUNCTION ==================== #
def prediction_with_lightgbm_model(
    trained_model,
    X_test
):
    """
    GENERATE PREDICTIONS USING TRAINED LIGHTGBM MODEL
    """

    PREDICTIONS = trained_model.predict(X_test)

    return PREDICTIONS


# =====================================================================
# HELPER FUNCTION FOR GENERATING FEATURE IMPORTANCE
# =====================================================================

def get_feature_importance(
    model,
    feature_names
):
    """
    RETURN FEATURE IMPORTANCE DATAFRAME
    """

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": (
                model.feature_importances_
            ),
        }
    )

    importance_df = (
        importance_df
        .sort_values(
            by="importance",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    return importance_df


# =================================================
# GET TOP N FEATURE IMPORTANCE
# =================================================

def get_top_features(
    model,
    feature_names,
    top_n: int = 10
):
    """
    RETURN TOP N FEATURES
    """

    importance_df = (
        get_feature_importance(
            model,
            feature_names
        )
    )

    return importance_df.head(top_n)