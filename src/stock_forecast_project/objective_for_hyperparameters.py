# ========================= OPTIMIZATION OBJECTIVE UTILITIES ==========================

"""
OPTIMIZATION OBJECTIVE UTILITIES.

PROVIDES ACCESS TO:

- MODEL ESTIMATORS
- SEARCH SPACES

FOR HYPERPARAMTER OPTIMIZATION
"""


# IMPORT LIBRARIES AND DEPENDENCIES
from stock_forecast_project.search_hyperparameters import (
    SEARCH_SPACES,
)
from stock_forecast_project.random_forest import (
    build_random_forest_parameters,
)
from stock_forecast_project.xgboost_model import (
    build_xgboost_model_parameters,
)
from stock_forecast_project.lightgbm_model import (
    build_lightgbm_model_parameters,
)
from stock_forecast_project.catboost_model import (
    build_catboost_model_parameters,
)


# =============================================================================
# MODEL BUILDER REGISTRY
# =============================================================================

MODEL_BUILDERS = {

    "random_forest":
        build_random_forest_parameters,

    "xgboost":
        build_xgboost_model_parameters,

    "lightgbm":
        build_lightgbm_model_parameters,

    "catboost":
        build_catboost_model_parameters,
}


# RETRIEVE SEARCH HYPERPARAMETERS
# =============================================================================
# GET SEARCH HYPERPARAMETERS
# =============================================================================

def get_search_hyperparameters(
    model_name: str,
):
    """
    RETRIEVE MODEL SEARCH HYPERPARAMETERS

    Parameters
    ----------
    model_name: str

    Returns
    -------
    dict
    """

    model_name = (
        model_name.lower()
    )

    if model_name not in SEARCH_SPACES:

        raise KeyError(
            f"UNSUPPORTED MODEL: "
            f"{model_name}"
        )

    return SEARCH_SPACES[model_name]


# RETRIEVE MODEL BUILDER
# =============================================================================
# GET MODEL BUILDER
# =============================================================================

def get_model_builder(
    model_name: str,
):
    """
    RETRIEVE MODEL BUILDER

    Parameters
    ----------
    model_name : str

    Returns
    -------
    Callable
    """

    model_name = (
        model_name.lower()
    )

    if model_name not in MODEL_BUILDERS:

        raise KeyError(
            f"UNSUPPORTED MODEL: "
            f"{model_name}"
        )

    return MODEL_BUILDERS[model_name]


# =========== CREATE BASE ESTIMATOR ===========================================
""" THIS FUNCTION WILL BE CALLED BY THE OPTIMIZER """

# =============================================================================
# CREATE ESTIMATOR
# =============================================================================

def create_estimator(
    model_name: str,
):
    """
    CREATE ESTIMATOR USING DEFAULT CONFIGURATION

    Parameters
    ----------
    model_name: str

    Returns
    -------
    Estimator
    """

    model_builder = (
        get_model_builder(model_name)
    )

    return model_builder()


# OBJECTIVE FUNCTION ORCHESTRATION
# =============================================================================
# GET OPTIMIZATION OBJECTS
# =============================================================================

def get_optimization_objects(
    model_name: str,
):
    """
    RETRIEVE ESTIMATOR AND CORRESPONDING SERCH HYPERPARAMETERS

    Parameters
    ----------
    model_name: str

    Returns
    -------
    tuple
        (
            estimator,
            search_space
        )
    """

    estimator = (
        create_estimator(
            model_name
        )
    )

    search_space = (
        get_search_hyperparameters(
            model_name
        )
    )

    return (estimator, search_space)