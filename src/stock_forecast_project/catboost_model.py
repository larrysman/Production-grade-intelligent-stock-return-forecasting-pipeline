# =================== CATBOOST MODEL TRAINING =================== #

"""
CATBOOST MODEL FOR FORECASTING NEXT DAY STOCK RETURNS
THIS PIPELINE IS DESIGNED TO TRAIN A CATBOOST MODEL FOR PREDICTING NEXT DAY STOCK RETURNS
"""

# IMPORT LIBRARIES AND DEPENDENCIES
from catboost import CatBoostRegressor
import pandas as pd

# ========================================================================== #
# ====================== THE MODEL TRAINING FUNCTIONS ====================== #
# ========================================================================== #

# =================== BUILD CATBOOST MODEL WITH PARAMETERS ==================== #
def build_catboost_model_parameters(
    ITERATIONS: int = 500,
    DEPTH: int = 10,
    LEARNING_RATE: float = 0.05,
    RANDOM_STATE: int = 42,
    VERBOSITY: bool = False    
):
    """
    BUILD CATBOOST MODEL PARAMETERS

    Parameters
    ----------
    ITERATIONS : int, DEFAULT = 500
    - NUMBER OF BOOSTING ROUNDS TO BUILD

    DEPTH : int, DEFAULT = 10
    - MAXIMUM DEPTH OF EACH TREE

    LEARNING_RATE : float, DEFAULT = 0.05
    - LEARNING RATE FOR GRADIENT BOOSTING
 
    RANDOM_STATE : int, DEFAULT = 42
    - SEED FOR RANDOM NUMBER GENERATION - USED FOR REPRODUCIBILITY

    Returns
    -------
    CATBOOSTREGRESSOR
    """
    
    # INSTANTIATE CATBOOST REGRESSOR MODEL
    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=ITERATIONS,
        depth=DEPTH,
        learning_rate=LEARNING_RATE,
        random_state=RANDOM_STATE,
        verbose=VERBOSITY
    )

    return model


# ==================== TRAINING FUNCTION ==================== #
def training_catboost_model(
    X_train,
    y_train,
    **kwargs
):
    """
    TRAINING CATBOOSTREGRESSOR MODEL

    Parameters
    ----------
    X_train : pd.DataFrame
    y_train : pd.Series

    Return
    ----------
    CATBOOSTREGRESSOR
    """
    trained_model = build_catboost_model_parameters(**kwargs)
    trained_model.fit(X_train, y_train)

    return trained_model


# ==================== PREDICTION FUNCTION ==================== #
def prediction_with_catboost_model(
    trained_model,
    X_test
):
    """
    GENERATE PREDICTIONS USING TRAINED CATBOOSTREGRESSOR MODEL

    Parameters
    -----------
    trained_model: CATBOOSTREGRESSOR

    X_test: pd.DataFrame

    Returns
    -----------
    np.ndarray
    """

    PREDICTIONS = trained_model.predict(X_test)

    return PREDICTIONS


# =====================================================================
# HELPER FUNCTION FOR GENERATING FEATURE IMPORTANCE
# =====================================================================

def get_feature_importance(
    model,
    feature_names
) -> pd.DataFrame:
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