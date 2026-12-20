# =============== COMPARING ALL THE TREE-BASED TRAINED MODEL FOR STOCK FORECASTING =============== #

"""
COMPARING TRAINED MACHINE LEARNING TRAINED MODELS FOR FORECASTING NEXT DAY STOCK RETURNS

Example
----------
run from the terminal: python scripts/compare_trained_ml_models.py
"""

# IMPORT LIBRARIES AND DEPENDENCIES
from pathlib import Path
import pandas as pd


# =============================================================================
# COMBINED LEADERSHIP SUMMARY REPORT PATHS
# =============================================================================

try:
    PROJECT_ROOT = (Path(__file__).resolve().parent.parent)
except NameError:
    PROJECT_ROOT = (Path.cwd())


RESULTS_DIR = (PROJECT_ROOT/"reports"/"results")

# COMPARE BEST REGRESSOR MODEL DIRECTORY
LEADERBOARD_DIR = (PROJECT_ROOT/"leaderboard_summary")

LEADERBOARD_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# LOAD METRICS
# =============================================================================

# def load_metrics():

#     metric_files = list(
#         RESULTS_DIR.glob(
#             "*.csv"
#         )
#     )

#     if not metric_files:

#         raise FileNotFoundError(
#             f"NO METRIC FILES FOUND IN:\n"
#             f"{RESULTS_DIR}"
#         )

#     metrics_dfs = []

#     for file in metric_files:

#         df = pd.read_csv(
#             file
#         )

#         df["source_file"] = (
#             file.name
#         )

#         metrics_dfs.append(
#             df
#         )

#     leaderboard_df = pd.concat(
#         metrics_dfs,
#         ignore_index=True,
#     )

#     return leaderboard_df


# # =============================================================================
# # CREATE LEADERBOARD
# # =============================================================================

# def create_leaderboard():

#     leaderboard_df = (
#         load_metrics()
#     )

#     leaderboard_df = (
#         leaderboard_df
#         .sort_values(
#             by="rmse",
#             ascending=True
#         )
#         .reset_index(drop=True)
#     )

#     leaderboard_df.insert(
#         0,
#         "rank",
#         range(
#             1,
#             len(
#                 leaderboard_df
#             ) + 1
#         ),
#     )

#     return leaderboard_df


# # =============================================================================
# # SAVE LEADERBOARD
# # =============================================================================

# def save_leaderboard(
#     leaderboard_df: pd.DataFrame
# ):

#     output_file = (LEADERBOARD_DIR/"model_leaderboard.csv")

#     leaderboard_df.to_csv(
#         output_file,
#         index=False
#     )

#     return output_file


# # ==============================================================================
# # DISPLAY SUMMARY
# # ==============================================================================

# def display_summary(
#     leaderboard_df: pd.DataFrame
# ):

#     print("\nMODEL LEADERBOARD")

#     print("=" * 80)

#     print(
#         leaderboard_df[
#             [
#                 "rank",
#                 "source_file",
#                 "mae",
#                 "rmse",
#                 "r2",
#                 "direction_accuracy",
#             ]
#         ]
#     )

#     print("=" * 80)

#     champion = (
#         leaderboard_df
#         .iloc[0]
#     )

#     print("\nCHAMPION MODEL")

#     print("-" * 80)

#     print(
#         f"File: "
#         f"{champion['source_file']}"
#     )

#     print(
#         f"RMSE: "
#         f"{champion['rmse']:.6f}"
#     )

#     print(
#         f"Direction Accuracy: "
#         f"{champion['direction_accuracy']:.6f}"
#     )

#     print("-" * 80)


# # =============================================================================
# # MAIN FUNCTION ORCHESTRATION
# # =============================================================================

# def main():

#     leaderboard_df = (
#         create_leaderboard()
#     )

#     leaderboard_path = (
#         save_leaderboard(
#             leaderboard_df
#         )
#     )

#     display_summary(
#         leaderboard_df
#     )

#     print(
#         f"\nLeaderboard Saved To:\n"
#         f"{leaderboard_path}"
#     )


# if __name__ == "__main__":
#     main()



# UPDATED VERSION WITH METADATA INSTEAD OF SAVING FROM SOURCEFILE 
# =============================================================================
# LOAD METRICS
# =============================================================================

def load_metrics():

    metric_files = list(
        RESULTS_DIR.glob(
            "*.csv"
        )
    )

    if not metric_files:

        raise FileNotFoundError(
            f"NO METRIC FILES FOUND IN:\n"
            f"{RESULTS_DIR}"
        )

    metrics_dfs = []

    for file in metric_files:

        df = pd.read_csv(
            file
        )

        df["source_file"] = (
            file.name
        )

        metrics_dfs.append(
            df
        )

    leaderboard_df = pd.concat(
        metrics_dfs,
        ignore_index=True,
    )

    return leaderboard_df


# =============================================================================
# CREATE LEADERBOARD
# =============================================================================

def create_leaderboard():

    leaderboard_df = (
        load_metrics()
    )

    leaderboard_df = (
        leaderboard_df
        .sort_values(
            by=["rmse", "direction_accuracy"],
            ascending=[True, False]
        )
        .reset_index(drop=True)
    )

    leaderboard_df.insert(
        0,
        "rank",
        range(
            1,
            len(
                leaderboard_df
            ) + 1
        ),
    )

    return leaderboard_df


# =============================================================================
# SAVE LEADERBOARD
# =============================================================================

def save_leaderboard(
        leaderboard_df: pd.DataFrame
):
    """
    SAVE MODEL LEADERBOARD WITH METADATA

    Parameters
    ----------
    leaderboard_df: pd.DataFrame

    Returns
    ---------
    Path
    - Path to leaderboard file
    """

    leaderboard_to_save = (
        leaderboard_df[
            [
                "rank",
                "ticker",
                "model",
                "version",
                "mae",
                "rmse",
                "r2",
                "direction_accuracy"
            ]
        ]
        .copy()
    )

    output_file = (LEADERBOARD_DIR/"model_metrics_leaderboard.csv")

    leaderboard_to_save.to_csv(
        output_file,
        index=False
    )

    return output_file


# ==============================================================================
# DISPLAY SUMMARY
# ==============================================================================

def display_summary(
    leaderboard_df: pd.DataFrame
):

    print("\nMODEL LEADERBOARD: ")
    print("=" * 100)
    print(
        leaderboard_df[
            [
                "rank",
                "ticker",
                "model",
                "version",
                "mae",
                "rmse",
                "r2",
                "direction_accuracy",
            ]
        ]
    )

    print("=" * 100)

    champion = (
        leaderboard_df
        .iloc[0]
    )

    print("\nCHAMPION MODEL: ")

    print("-" * 100)

    print(
        f"TICKER: {champion['ticker']}"    
    )

    print(
        f"MODEL: {champion['model']}"
    )

    print(
        f"VERSION: {champion['version']}"
    )

    print(
        f"RMSE: {champion['rmse']:.6f}"    
    )

    print(
        f"DIRECTION ACCURACY: {champion['direction_accuracy']:.6f}"    
    )

    print("-" * 100)


# =============================================================================
# MAIN FUNCTION ORCHESTRATION
# =============================================================================

def main():

    leaderboard_df = (
        create_leaderboard()
    )

    leaderboard_path = (
        save_leaderboard(
            leaderboard_df
        )
    )

    display_summary(
        leaderboard_df
    )

    print(
        f"\nMODEL METRICS LEADERBOARD SAVED TO:\n"
        f"{str(leaderboard_path).split('stock_forecast_project')[-1]}"
    )


if __name__ == "__main__":
    main()