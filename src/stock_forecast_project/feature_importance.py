# STAGE 07 ================== FEATURE IMPORTANCE =========================== #
"""
This mdoule will complement explainability.py, which was created for SHAP analysis.

The two modules will have separate responsibilities:
- explainability.py: SHAP explanations.
- feature_importance.py: Built-in feature importance and permutation importance.

OBJECTIVES:
This module will provide three functions:
- get_builtin_feature_importance(): extract importance scores from the trained estimator
- get_permutation_feature_importance(): calculate permutation importance
- compare_feature_importance(): compare the ranking from both methods

"""


"""
MODEL FEATURE IMPORTANCE

FEATURE IMPORTANCE UTILITIES
Provides reusable functions for:
- Built-in feature importance
- Permutation feature importance
- Comparing feature importance methods

Supported Models
----------------
Random Forest
XGBoost
LightGBM
CatBoost
"""

# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

# =============================================================================
# BUILT-IN FEATURE IMPORTANCE
# =============================================================================

def get_builtin_feature_importance(
    trained_model,
    features_df: pd.DataFrame
) -> pd.DataFrame:
    """
    EXTRACT BUILT-IN FEATURE IMPORTANCE FROM A TRAINED TREE-BASED MODEL

    Parameters
    ----------
    trained_model: object
        Trained machine learning model

    features_df: pd.DataFrame
        Feature dataset (matrix) containing feature names

    Returns
    -------
    pd.DataFrame
        Features ranked by built-in importance
    """

    # VALIDATE FEATURE DATAFRAME

    if not isinstance(features_df, pd.DataFrame):
        raise TypeError("X MUST BE A PANDAS DATAFRAME")

    if features_df.empty:
        raise ValueError("FEATURE DATAFRAME CANNOT BE EMPTY")

    # CHECK MODEL SUPPORT

    if not hasattr(trained_model, "feature_importances_"):
        raise AttributeError("MODEL DOES NOT SUPPORT BUILT-IN FEATURE IMPORTANCE")

    # EXTRACT IMPORTANCE SCORES

    importance_values = np.asarray(trained_model.feature_importances_)

    feature_names = features_df.columns.tolist()

    # VALIDATE FEATURE DIMENSIONS

    if len(importance_values) != len(feature_names):
        raise ValueError("NUMBER OF FEATURE IMPORTANCE VALUES DOES NOT MATCH FEATURE COLUMNS")

    # CREATE IMPORTANCE DATAFRAME

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance_values,
        }
    )

    # SORT BY IMPORTANCE

    importance_df = (
        importance_df
        .sort_values(
            by="importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return importance_df


# =============================================================================
# PERMUTATION FEATURE IMPORTANCE
# =============================================================================

def get_permutation_feature_importance(
    trained_model,
    features_df: pd.DataFrame,
    target: pd.Series,
    n_repeats: int,
    scoring: str,
    random_state: int,
    n_jobs: int,
) -> pd.DataFrame:
    """
    Calculate permutation feature importance using a trained machine learning model

    Parameters
    ----------
    trained_model: object
        Trained estimator

    features_df: pd.DataFrame
        Feature matrix

    target: pd.Series
        Actual target values

    n_repeats: int
        Number of shuffling repetitions

    scoring: str
        Evaluation metric

    random_state: int
        Random seed for reproducibility

    n_jobs: int
        Number of parallel workers

    Returns
    -------
    pd.DataFrame
        Features ranked by permutation importance
    """

    # VALIDATE INPUT DATA

    if not isinstance(features_df, pd.DataFrame):
        raise TypeError("X MUST BE A PANDAS DATAFRAME")

    if features_df.empty:
        raise ValueError("FEATURE DATAFRAME CANNOT BE EMPTY")

    if len(features_df) != len(target):
        raise ValueError("FEATURES AND TARGET MUST HAVE THE SAME LENGTH")

    if n_repeats < 1:
        raise ValueError("N_REPEATS MUST BE POSITIVE")

    # CALCULATE PERMUTATION IMPORTANCE

    permutation_results = permutation_importance(
        estimator=trained_model,
        X=features_df,
        y=target,
        n_repeats=n_repeats,
        scoring=scoring,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # CREATE IMPORTANCE DATAFRAME

    importance_df = pd.DataFrame(
        {
            "feature": features_df.columns.tolist(),

            "importance_mean": permutation_results.importances_mean,

            "importance_std": permutation_results.importances_std
        }
    )

    # SORT BY MEAN IMPORTANCE

    importance_df = (
        importance_df
        .sort_values(
            by="importance_mean",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return importance_df


# =============================================================================
# COMPARE FEATURE IMPORTANCE METHODS
# =============================================================================

def compare_feature_importance(
    builtin_importance_df: pd.DataFrame,
    permutation_importance_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Compare built-in and permutation
    feature importance rankings.

    Parameters
    ----------
    builtin_importance_df: pd.DataFrame
        Built-in feature importance results

    permutation_importance_df: pd.DataFrame
        Permutation importance results

    Returns
    -------
    pd.DataFrame
        Combined feature importance rankings
    """

    # VALIDATE REQUIRED COLUMNS

    builtin_required = {
        "feature",
        "importance"
    }

    permutation_required = {
        "feature",
        "importance_mean",
        "importance_std"
    }

    if not builtin_required.issubset(builtin_importance_df.columns):
        raise ValueError("MISSING BUILT-IN IMPORTANCE COLUMNS")

    if not permutation_required.issubset(permutation_importance_df.columns):
        raise ValueError("MISSING PERMUTATION IMPORTANCE COLUMNS")

    # RENAME BUILT-IN IMPORTANCE COLUMN

    builtin_df = builtin_importance_df.rename(columns={"importance": "builtin_importance"})

    # MERGE BOTH IMPORTANCE RESULTS

    comparison_df = pd.merge(
        builtin_df,
        permutation_importance_df,
        on="feature",
        how="inner",
        validate="one_to_one",
    )

    # CALCULATE FEATURE RANKINGS

    comparison_df["builtin_rank"] = (
        comparison_df["builtin_importance"]
        .rank(
            ascending=False,
            method="min"
        )
        .astype(int)
    )

    comparison_df["permutation_rank"] = (
        comparison_df["importance_mean"]
        .rank(
            ascending=False,
            method="min"
        )
        .astype(int)
    )

    # SORT BY PERMUTATION RANKING

    comparison_df = (
        comparison_df
        .sort_values(
            by="permutation_rank",
            ascending=True
        )
        .reset_index(drop=True)
    )

    return comparison_df