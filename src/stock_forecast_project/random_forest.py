# =================== RANDOM FOREST MODEL TRAINING =================== #

"""
RANDOM FOREST MODEL FOR FORECASTING NEXT DAY STOCK RETURNS
THIS PIPELINE IS DESIGNED TO TRAIN A RANDOM FOREST MODEL FOR PREDICTING NEXT DAY STOCK RETURNS
"""

# IMPORT LIBRARIES AND DEPENDENCIES
from sklearn.ensemble import RandomForestRegressor

# ========================================================================== #
# ====================== THE MODEL TRAINING FUNCTIONS ====================== #
# ========================================================================== #

# =================== BUILD RANDOM FOREST MODEL WITH PARAMETERS ==================== #
def build_random_forest_parameters(
    N_ESTIMATORS: int = 500,
    MAX_DEPTH: int | None = 10,
    MIN_SAMPLES_SPLIT: int = 5,
    MIN_SAMPLES_LEAF: int = 2,
    RANDOM_STATE: int = 42,
    N_JOBS: int = -1
):
    """
    BUILD RANDOM FOREST MODEL

    Parameters
    ----------
    N_ESTIMATORS : int

    MAX_DEPTH : int | None

    MIN_SAMPLES_SPLIT : int

    MIN_SAMPLES_LEAF : int

    RANDOM_STATE : int

    N_JOBS : int

    Returns
    -------
    RANDOMFORESTREGRESSOR
    """
    # INSTANTIATE RANDOM FOREST REGRESSOR MODEL
    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS
    )

    return model

# ==================== TRAINING FUNCTION ==================== #
def training_random_forest_model(
    X_train,
    y_train,
    **kwargs
):
    """
    TRAINING RANDOM FOREST MODEL
    """
    trained_model = build_random_forest_parameters(**kwargs)
    trained_model.fit(X_train, y_train)

    return trained_model

# ==================== PREDICTION FUNCTION ==================== #
def prediction_with_random_forest_model(
    trained_model,
    X_test
):
    """
    GENERATE PREDICTIONS USING TRAINED RANDOM FOREST MODEL
    """

    return trained_model.predict(X_test)