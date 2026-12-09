# ================= HYPERPARAMETER OPTIMIZATION CONFIGURATION =====================

"""
HYPERPARAMETER OPTIMIZATION CONFIGURATION

THIS IS THE CONFIGURATION FILE FOR STORING THE RANDOM SEARCH CV PARAMETERS
"""

# =============================================================================
# RANDOMIZED SEARCH CONFIGURATION - PRODUCTION CONFIGURATION
# =============================================================================

RANDOM_SEARCH_CONFIG = {

    "N_ITER": 25,

    "CV": 5,

    "SCORING":
        "neg_root_mean_squared_error",

    "RANDOM_STATE": 42,

    "N_JOBS": -1,

    "VERBOSE": 1,

    "REFIT": True,
}



# =============================================================================
# RANDOMIZED SEARCH CONFIGURATION - TEST CONFIGURATION
# =============================================================================

TEST_RANDOM_SEARCH_CONFIG = {

    "N_ITER": 2,

    "CV": 2,

    "SCORING":
        "neg_root_mean_squared_error",

    "RANDOM_STATE": 42,

    "N_JOBS": -1,

    "VERBOSE": 0,

    "REFIT": True,
}