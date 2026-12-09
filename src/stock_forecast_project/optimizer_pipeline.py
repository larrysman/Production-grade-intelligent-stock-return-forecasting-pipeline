# HYPERPARAMETER OPTIMIZER

"""
HYPERPARAMETER OPTIMIZER
"""

# IMPORT LIBRARIES AND DEPENDENCIES
import pandas as pd
from sklearn.model_selection import (RandomizedSearchCV)
from stock_forecast_project.objective_for_hyperparameters import (get_optimization_objects)
from stock_forecast_project.optimization_config import (RANDOM_SEARCH_CONFIG)


# =============================================================================
# OPTIMIZE MODEL - OPTIMIZATION FUNCTION
# =============================================================================

def optimize_model(
    model_name: str,
    X_train,
    y_train,
    optimization_config: dict,
):
    """
    OPTIMIZE ANY CHAMPION MODEL
    """

    estimator, search_space = (
        get_optimization_objects(
            model_name=model_name
        )
    )

    optimizer = (
        RandomizedSearchCV(
            estimator=estimator,

            param_distributions=search_space,
            n_iter=optimization_config["N_ITER"],
            cv=optimization_config["CV"],
            scoring=optimization_config["SCORING"],
            random_state=optimization_config["RANDOM_STATE"],
            n_jobs=optimization_config["N_JOBS"],
            verbose=optimization_config["VERBOSE"],
            refit=optimization_config["REFIT"],
        )
    )

    optimizer.fit(X_train, y_train)

    return optimizer


# VERSION 1
# def optimize_model(
#     model_name: str,
#     X_train,
#     y_train,
#     optimization_config: dict,
# ):
#     """
#     OPTIMIZE ANY CHAMPION MODEL
#     """

#     estimator, search_space = (
#         get_optimization_objects(
#             model_name=model_name
#         )
#     )

#     optimizer = (
#         RandomizedSearchCV(
#             estimator=estimator,

#             param_distributions=search_space,

#             n_iter=RANDOM_SEARCH_CONFIG[
#                 "N_ITER"
#             ],

#             cv=RANDOM_SEARCH_CONFIG[
#                 "CV"
#             ],

#             scoring=RANDOM_SEARCH_CONFIG[
#                 "SCORING"
#             ],

#             random_state=RANDOM_SEARCH_CONFIG[
#                 "RANDOM_STATE"
#             ],

#             n_jobs=RANDOM_SEARCH_CONFIG[
#                 "N_JOBS"
#             ],

#             verbose=RANDOM_SEARCH_CONFIG[
#                 "VERBOSE"
#             ],

#             refit=RANDOM_SEARCH_CONFIG[
#                 "REFIT"
#             ],
#         )
#     )

#     optimizer.fit(
#         X_train,
#         y_train,
#     )

#     return optimizer


# =============================================================================
# BEST ESTIMATOR
# =============================================================================

def get_best_estimator(
    optimizer,
):
    """
    RETURN BEST ESTIMATOR
    """

    return (optimizer.best_estimator_)


# =============================================================================
# BEST PARAMETERS
# =============================================================================

def get_best_parameters(
    optimizer,
):
    """
    RETURN BEST PARAMETER SET
    """

    return (optimizer.best_params_)


# =============================================================================
# BEST SCORE
# =============================================================================

def get_best_score(
    optimizer,
):
    """
    RETURN BEST OPTIMIZATION SCORE
    """

    return (optimizer.best_score_)


# =============================================================================
# OPTIMIZATION SUMMARY
# =============================================================================

def get_optimization_summary(
    optimizer,
):
    """
    RETURN OPTIMIZATION RESULTS
    """

    return {
        "best_score": optimizer.best_score_,

        "best_params": optimizer.best_params_,
    }



# =============================================================================
# RESULTS DATAFRAME
# =============================================================================

def get_search_results(
    optimizer,
):
    """
    RETURN SEARCH RESULTS DATAFRAME
    """

    results_df = pd.DataFrame(
        optimizer.cv_results_
    )

    return results_df