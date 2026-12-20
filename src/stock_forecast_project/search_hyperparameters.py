# ================================= PARAMETERS FOR OPTIMIZATION ============================

"""
HYPERPARAMETER SEARCH SPACES

A SINGLE SOURCE OF TRUTH FOR ALL TUNABLE PARAMETERS IN THE PROJECT

CENTRAL REPOSITORY FOR ALL MODEL SEARCH HYPERPARAMETERS
"""

# ======================= ALL TRAINED MODELS ==================================
# =============================================================================
# RANDOM FOREST TRAINED MODEL
# =============================================================================

RANDOM_FOREST_SEARCH_SPACE = {

    "n_estimators": [
        100,
        300,
        # 500,
        # 800,
        # 1000,
    ],

    "max_depth": [
        3,
        5,
        # 8,
        # 10,
        # 15,
        # None,
    ],

    "min_samples_split": [
        2,
        5,
        # 10,
        # 20,
    ],

    "min_samples_leaf": [
        1,
        2,
        # 4,
        # 8,
    ],
}
  

# =============================================================================
# XGBOOST TRAINED MODEL
# =============================================================================

XGBOOST_SEARCH_SPACE = {

    "n_estimators": [
        100,
        300,
        500,
        800,
        1000,
    ],

    "max_depth": [
        3,
        5,
        8,
        10,
        15,
    ],

    "learning_rate": [
        0.001,
        0.01,
        0.05,
        0.10,
        0.20,
    ],

    "subsample": [
        0.60,
        0.80,
        1.00,
    ],

    "colsample_bytree": [
        0.60,
        0.80,
        1.00,
    ],
}


# =============================================================================
# LIGHTGBM
# =============================================================================

LIGHTGBM_SEARCH_SPACE = {

    "n_estimators": [
        100,
        300,
        500,
        800,
        1000,
    ],

    "max_depth": [
        3,
        5,
        8,
        10,
        15,
        -1,
    ],

    "learning_rate": [
        0.001,
        0.01,
        0.05,
        0.10,
        0.20,
    ],

    "num_leaves": [
        15,
        31,
        63,
        127,
    ],

    "subsample": [
        0.60,
        0.80,
        1.00,
    ],

    "colsample_bytree": [
        0.60,
        0.80,
        1.00,
    ],
}


# =============================================================================
# CATBOOST
# =============================================================================

CATBOOST_SEARCH_SPACE = {

    "iterations": [
        100,
        300,
        500,
        800,
        1000,
    ],

    "depth": [
        3,
        5,
        8,
        10,
        12,
    ],

    "learning_rate": [
        0.001,
        0.01,
        0.05,
        0.10,
        0.20,
    ],
}


# =============================================================================
# LOOKUP DICTIONARY
# =============================================================================

SEARCH_SPACES = {

    "random_forest":
        RANDOM_FOREST_SEARCH_SPACE,

    "xgboost":
        XGBOOST_SEARCH_SPACE,

    "lightgbm":
        LIGHTGBM_SEARCH_SPACE,

    "catboost":
        CATBOOST_SEARCH_SPACE,
}