# STAGE 07 ======================= EXPLAINABILITY USING SHAP ================================== #

"""
SHAP -> SHapley Additive exPlanations
It is a technique used in Explainable Artificial Intelligence (XAI) to interpret machine learning predictions.
SHAP is based on Shapley values from cooperative game theory and helps explain how individual features contribute to a model's prediction.
"""

"""
OBJECTIVES:
- Which features contribute most to the champion model's predictions?
- How important are historical returns, volatility, trading volume, RSI, and MACD?
- How do individual features affect predicted next-day returns?
- Are the most influential features financially interpretable?
- Are model explanations consistent across different observations?


PURPOSE:
This module will contain reusable SHAP explanation functions and must:
- Accept any trained champion model.
- Accept the feature DataFrame.
- Generate SHAP explanations.
- Support global and local explanations.
- Return results usable by notebooks and scripts.

TECHNIQUES:
- Built-in Feature Importance: Examine feature importance reported by the trained model
- Permutation Importance: Measure changes in model performance when individual features are shuffled
- SHAP: Explain individual predictions and summarize global feature contributions

"""


"""
MODEL EXPLAINABILITY
SHAP EXPLANATION UTILITIES: PROVIDES REUSABLE FUNCTIONS FOR:
- CREATING A SHAP TREEEXPLAINER
- GENERATING SHAP EXPLANATIONS
- CALCULATING GLOBAL SHAP IMPORTANCE
- EXTRACTING LOCAL PREDICTION EXPLANATIONS

COMPATIBLE WITH:
- Random Forest
- XGBoost
- LightGBM
- CatBoost
"""

# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================

import numpy as np
import pandas as pd
import shap


# =============================================================================
# CREATE SHAP EXPLAINER
# =============================================================================

def create_shap_explainer(
    trained_model
):
    """
    CREATE A SHAP TREEEXPLAINER FOR A TRAINED TREE-BASED MODEL

    Parameters
    ----------
    trained_model: object
        TRAINED MACHINE LEARNING ESTIMATOR

    Returns
    -------
    shap.TreeExplainer
        SHAP EXPLAINER OBJECT
    """

    shap_explainer = shap.TreeExplainer(trained_model)

    return shap_explainer


# =============================================================================
# GENERATE SHAP EXPLANATIONS
# =============================================================================

def generate_shap_explanations(
    trained_model,
    features_df: pd.DataFrame
):
    """
    GENERATE SHAP EXPLANATIONS FOR THE SUPPLIED FEATURE DATASETS

    Parameters
    ----------
    trained_model: object
        TRAINED MODEL

    features_df: pd.DataFrame
        FEATURE DATASET (MATRIX)

    Returns
    -------
    shap.Explanation
        SHAP EXPLANATION OBJECT
    """

    if not isinstance(features_df, pd.DataFrame):
        raise TypeError("FEATURE DATASTE MUST BE A PANDAS DATAFRAME")

    if features_df.empty:
        raise ValueError("FEATURE DATAFRAME CANNOT BE EMPTY")

    # CREATE EXPLAINER

    shap_explainer = create_shap_explainer(trained_model)

    # GENERATE EXPLANATIONS

    shap_explanations = shap_explainer(features_df)

    return shap_explanations


# =============================================================================
# GLOBAL SHAP FEATURE IMPORTANCE
# =============================================================================

def calculate_global_shap_importance(
    shap_explanations,
    feature_names
) -> pd.DataFrame:
    """
    CALCULATE GLOBAL SHAP FEATURE IMPORTANCE USING MEAN ABSOLUTE SHAP VALUES

    Parameters
    ----------
    shap_explanations: shap.Explanation
        SHAP EXPLANATION OBJECT

    feature_names: list
        LIST OF FEATURE NAMES

    Returns
    -------
    pd.DataFrame
        FEATURES RANKED BY SHAP IMPORTANCE
    """

    shap_values = np.asarray(shap_explanations.values)

    if shap_values.ndim != 2:
        raise ValueError("EXPECTED TWO-DIMENSIONAL SHAP VALUES")

    if shap_values.shape[1] != len(feature_names):
        raise ValueError("FEATURE NAMES DO NOT MATCH SHAP VALUES")

    # CALCULATE MEAN ABSOLUTE SHAP VALUES

    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
        }
    )

    importance_df = (
        importance_df.sort_values(by="mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return importance_df


# =============================================================================
# LOCAL SHAP EXPLANATION
# =============================================================================

def get_local_shap_explanation(
    shap_explanations,
    observation_index: int
):
    """
    EXTRACT THE SHAP EXPLANATION FOR ONE OBSERVATION

    Parameters
    ----------
    shap_explanations: shap.Explanation
        COMPLETE SHAP EXPLANATIONS

    observation_index: int
        POSITION OF THE OBSERVATION

    Returns
    -------
    shap.Explanation
        EXPLANATION FOR THE SELECTED OBSERVATION
    """

    if not isinstance(observation_index, int):
        raise TypeError("OBSERVATION INDEX MUST BE AN INTEGER")

    if not (0 <= observation_index < len(shap_explanations)):
        raise IndexError("OBSERVATION INDEX OUT OF RANGE")

    local_explanation = (shap_explanations[observation_index])

    return local_explanation