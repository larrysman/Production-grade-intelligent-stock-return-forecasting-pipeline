# STAGE 07 ============== GENERATE SHAP ANALYSIS ===================== #

"""

This script will reuse the SHAP functions already implemented in explainability.py.
I preserve the existing project structure, avoid retraining models, and keep the implementation straightforward.

OBJECTIVES:
The script will perform the following workflow:

Load the trained champion model.
Prepare the historical stock dataset.
Generate the engineered features.
Extract the chronological test dataset.
Generate SHAP explanations.
Calculate global SHAP feature importance.
Extract a local explanation for one prediction.
Generate SHAP visualizations.
Save SHAP analysis results under reports/explainability/.

I use shap.TreeExplainer, which supports the tree-based model families in the project, subject to compatible library versions.

Supported models:
- Random Forest
- XGBoost
- LightGBM
- CatBoost

To run on the terminal: python scripts/generate_shap_analysis.py --ticker MSFT --model random_forest --version v2

Customizable: python scripts/generate_shap_analysis.py --ticker MSFT --model random_forest --version v2 --period 10 --max-samples 300 --observation-index 25
"""


# =============================================================================
# IMPORT LIBRARIES AND DEPENDENCIES
# =============================================================================

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import shap

from stock_forecast_project.data_loader import (load_stock_data)
from stock_forecast_project.feature_eng_pipeline import (building_features)
from stock_forecast_project.model_utils import (
    splitting_df_into_features_target,
    time_series_train_test_split,
    load_trained_model
)
from stock_forecast_project.explainability import (
    generate_shap_explanations,
    calculate_global_shap_importance,
    get_local_shap_explanation
)


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORTS_DIR = (PROJECT_ROOT/"reports"/"explainability"/"SHAP_ANALYSIS")


# =============================================================================
# DATASET PREPARATION
# =============================================================================

def prepare_dataset(
    ticker: str,
    period_selected: int,
    train_size: float,
):
    """
    Prepare the evaluation dataset using the existing forecasting pipeline

    Returns
    -------
    X_test: pd.DataFrame
        Chronological test features.
    """

    # LOAD HISTORICAL STOCK DATA
    df = load_stock_data(
        ticker=ticker
    )

    # SORT DATA CHRONOLOGICALLY

    df = (
        df.sort_values("date")
        .reset_index(drop=True)
    )

    # SELECT HISTORICAL ANALYSIS PERIOD
    end_date = df["date"].max()

    start_date = (
        end_date - pd.DateOffset(years=period_selected)
    )

    df = (df.loc[df["date"] >= start_date]
        .copy()
        .reset_index(drop=True)
    )

    # GENERATE ENGINEERED FEATURES
    feature_df = building_features(df)

    # CHRONOLOGICAL TRAIN/TEST SPLIT
    train_df, test_df = (
        time_series_train_test_split(
            feature_df,
            train_size=train_size,
        )
    )

    # EXTRACT TEST FEATURES
    X_test, y_test = (
        splitting_df_into_features_target(
            test_df
        )
    )

    return X_test


# =============================================================================
# GENERATE GLOBAL SHAP ANALYSIS
# =============================================================================

def generate_global_shap_analysis(
    trained_model,
    X_test: pd.DataFrame,
):
    """
    Generate SHAP explanations and calculate global feature importance

    Returns
    -------
    shap_explanations : shap.Explanation

    global_importance_df : pd.DataFrame
    """

    # GENERATE SHAP EXPLANATIONS
    shap_explanations = (
        generate_shap_explanations(
            trained_model=trained_model,
            features_df=X_test
        )
    )

    # CALCULATE GLOBAL FEATURE IMPORTANCE
    global_importance_df = (
        calculate_global_shap_importance(
            shap_explanations=shap_explanations,
            feature_names=X_test.columns.tolist(),
        )
    )

    return (shap_explanations, global_importance_df)


# =============================================================================
# GENERATE LOCAL SHAP ANALYSIS
# =============================================================================

def generate_local_shap_analysis(
    shap_explanations,
    X_test: pd.DataFrame,
    observation_index: int
):
    """
    Generate a local SHAP explanation for one selected observation.

    Returns
    -------
    local_explanation: shap.Explanation

    local_importance_df: pd.DataFrame
    """

    # EXTRACT LOCAL EXPLANATION
    local_explanation = (
        get_local_shap_explanation(
            shap_explanations=shap_explanations,
            observation_index=observation_index,
        )
    )

    # EXTRACT LOCAL SHAP VALUES
    local_shap_values = np.asarray(
        local_explanation.values
    )

    # EXTRACT ORIGINAL FEATURE VALUES
    feature_values = (
        X_test.iloc[observation_index]
    )

    # CREATE LOCAL IMPORTANCE DATAFRAME
    local_importance_df = pd.DataFrame(
        {
            "feature": X_test.columns.tolist(),

            "feature_value": feature_values.to_numpy(),

            "shap_value": local_shap_values,
        }
    )

    # CALCULATE ABSOLUTE SHAP VALUES
    local_importance_df["abs_shap_value"] = (local_importance_df["shap_value"].abs())

    # SORT BY ABSOLUTE CONTRIBUTION
    local_importance_df = (
        local_importance_df
        .sort_values(
            by="abs_shap_value",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    return (local_explanation, local_importance_df)


# =============================================================================
# SAVE SHAP REPORTS
# =============================================================================

def save_shap_reports(
    shap_explanations,
    global_importance_df: pd.DataFrame,
    local_importance_df: pd.DataFrame,
    feature_names: list,
    ticker: str,
    model_name: str,
    version: str,
    observation_index: int,
):
    """
    Save global SHAP importance,
    individual SHAP values,
    and local SHAP importance.
    """

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_prefix = (
        f"{ticker}_{model_name}_{version}"
    )

    # DEFINE OUTPUT PATHS
    global_path = (REPORTS_DIR/f"{file_prefix}_global_shap_importance.csv")

    shap_values_path = (REPORTS_DIR/f"{file_prefix}_shap_values.csv")

    local_path = (
        REPORTS_DIR
            /(f"{file_prefix}_local_shap_"
            f"observation_{observation_index}.csv"
        )
    )

    # SAVE GLOBAL IMPORTANCE
    global_importance_df.to_csv(
        global_path,
        index=False,
    )

    # CREATE SHAP VALUES DATAFRAME
    shap_values_df = pd.DataFrame(
        shap_explanations.values,
        columns=feature_names,
    )

    shap_values_df.insert(
        0,
        "observation_index",
        range(len(shap_values_df)),
    )

    # SAVE SHAP VALUES
    shap_values_df.to_csv(
        shap_values_path,
        index=False,
    )

    # SAVE LOCAL IMPORTANCE
    local_importance_df.to_csv(
        local_path,
        index=False,
    )

    return (global_path, shap_values_path, local_path)


# =============================================================================
# GENERATE SHAP VISUALIZATIONS
# =============================================================================

def generate_shap_plots(
    shap_explanations,
    local_explanation,
    ticker: str,
    model_name: str,
    version: str,
    observation_index: int,
):
    """
    Generate and save:

    1. Global SHAP bar plot.
    2. Global SHAP beeswarm plot.
    3. Local SHAP waterfall plot.
    """

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_prefix = (
        f"{ticker}_{model_name}_{version}"
    )

    # -------------------------------------------------------------------------
    # GLOBAL SHAP BAR PLOT
    # -------------------------------------------------------------------------

    global_bar_path = (
        REPORTS_DIR
        / f"{file_prefix}_shap_bar_plot.png"
    )

    plt.close("all")

    shap.plots.bar(
        shap_explanations,
        max_display=20,
        show=False,
    )

    plt.gcf().savefig(
        global_bar_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")

    # -------------------------------------------------------------------------
    # GLOBAL SHAP BEESWARM PLOT
    # -------------------------------------------------------------------------

    beeswarm_path = (
        REPORTS_DIR
        / f"{file_prefix}_shap_beeswarm_plot.png"
    )

    plt.close("all")

    shap.plots.beeswarm(
        shap_explanations,
        max_display=20,
        show=False,
    )

    plt.gcf().savefig(
        beeswarm_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")

    # -------------------------------------------------------------------------
    # LOCAL SHAP WATERFALL PLOT
    # -------------------------------------------------------------------------

    waterfall_path = (
        REPORTS_DIR
        / (
            f"{file_prefix}_shap_waterfall_"
            f"observation_{observation_index}.png"
        )
    )

    plt.close("all")

    shap.plots.waterfall(
        local_explanation,
        max_display=20,
        show=False,
    )

    plt.gcf().savefig(
        waterfall_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")

    return (
        global_bar_path,
        beeswarm_path,
        waterfall_path,
    )


# =============================================================================
# COMMAND-LINE ARGUMENTS
# =============================================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Generate global and local SHAP explanations for a trained stock forecasting model"
        )
    )

    # STOCK CONFIGURATION
    parser.add_argument(
        "--ticker",
        type=str,
        required=True,
        help="Stock ticker symbol.",
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=[
            "random_forest",
            "xgboost",
            "lightgbm",
            "catboost",
        ],
        help="Trained model name.",
    )

    parser.add_argument(
        "--version",
        type=str,
        required=True,
        help="Saved model version.",
    )

    # DATA CONFIGURATION

    parser.add_argument(
        "--period",
        type=int,
        default=10,
        help="Historical analysis period in years.",
    )

    parser.add_argument(
        "--train-size",
        type=float,
        default=0.80,
        help="Chronological training proportion.",
    )

    # SHAP CONFIGURATION

    parser.add_argument(
        "--max-samples",
        type=int,
        default=200,
        help="Maximum test observations used for SHAP analysis.",
    )

    parser.add_argument(
        "--observation-index",
        type=int,
        default=0,
        help="Position of the observation for local SHAP analysis.",
    )

    return parser.parse_args()


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():

    args = parse_arguments()

    ticker = args.ticker.strip().upper()

    model_name = args.model

    version = args.version

    # VALIDATE CONFIGURATION
    if args.period < 1:
        raise ValueError(
            "PERIOD MUST BE AT LEAST ONE YEAR."
        )

    if not 0 < args.train_size < 1:
        raise ValueError(
            "TRAIN SIZE MUST BE BETWEEN ZERO AND ONE."
        )

    if args.max_samples < 1:
        raise ValueError(
            "MAX_SAMPLES MUST BE POSITIVE."
        )

    if args.observation_index < 0:
        raise ValueError(
            "OBSERVATION INDEX CANNOT BE NEGATIVE."
        )

    print("\nGENERATING SHAP ANALYSIS REPORTS: ")

    print("-" * 100)
    print(f"TICKER: {ticker}")
    print(f"MODEL: {model_name}")
    print(f"VERSION: {version}")

    # -------------------------------------------------------------------------
    # STEP 1: LOAD TRAINED MODEL
    # -------------------------------------------------------------------------

    trained_model = load_trained_model(
        model_name=model_name,
        version=version,
        ticker=ticker,
    )

    print(
        "\nTRAINED MODEL LOADED SUCCESSFULLY..."
    )

    # -------------------------------------------------------------------------
    # STEP 2: PREPARE TEST DATASET
    # -------------------------------------------------------------------------

    X_test = prepare_dataset(
        ticker=ticker,
        period_selected=args.period,
        train_size=args.train_size,
    )

    if X_test.empty:
        raise ValueError(
            "TEST DATASET CANNOT BE EMPTY."
        )

    print(
        f"\nTOTAL TEST OBSERVATIONS: {len(X_test)}"
    )

    print(
        f"NUMBER OF FEATURES: {X_test.shape[1]}"
    )

    # -------------------------------------------------------------------------
    # STEP 3: SELECT SHAP ANALYSIS SAMPLE
    # -------------------------------------------------------------------------

    X_shap = (
        X_test
        .tail(args.max_samples)
        .copy()
        .reset_index(drop=True)
    )

    print(
        f"\nSHAP SAMPLE SIZE: {len(X_shap)}"
    )

    if args.observation_index >= len(X_shap):
        raise IndexError(
            "OBSERVATION INDEX EXCEEDS SHAP SAMPLE SIZE."
        )

    # -------------------------------------------------------------------------
    # STEP 4: GENERATE GLOBAL SHAP ANALYSIS
    # -------------------------------------------------------------------------

    (
        shap_explanations,
        global_importance_df,
    ) = generate_global_shap_analysis(
        trained_model=trained_model,
        X_test=X_shap,
    )

    # SUPPORT SINGLE-OUTPUT REGRESSION EXPLANATIONS

    shap_values = np.asarray(
        shap_explanations.values
    )

    if shap_values.ndim != 2:
        raise ValueError(
            "EXPECTED TWO-DIMENSIONAL SHAP VALUES "
            "FOR A SINGLE-OUTPUT REGRESSION MODEL."
        )

    # -------------------------------------------------------------------------
    # STEP 5: GENERATE LOCAL SHAP ANALYSIS
    # -------------------------------------------------------------------------

    (
        local_explanation,
        local_importance_df,
    ) = generate_local_shap_analysis(
        shap_explanations=shap_explanations,
        X_test=X_shap,
        observation_index=args.observation_index,
    )

    # -------------------------------------------------------------------------
    # STEP 6: SAVE SHAP REPORTS
    # -------------------------------------------------------------------------

    (
        global_path,
        shap_values_path,
        local_path,
    ) = save_shap_reports(
        shap_explanations=shap_explanations,
        global_importance_df=global_importance_df,
        local_importance_df=local_importance_df,
        feature_names=X_shap.columns.tolist(),
        ticker=ticker,
        model_name=model_name,
        version=version,
        observation_index=args.observation_index,
    )

    # -------------------------------------------------------------------------
    # STEP 7: GENERATE SHAP VISUALIZATIONS
    # -------------------------------------------------------------------------

    (
        global_bar_path,
        beeswarm_path,
        waterfall_path,
    ) = generate_shap_plots(
        shap_explanations=shap_explanations,
        local_explanation=local_explanation,
        ticker=ticker,
        model_name=model_name,
        version=version,
        observation_index=args.observation_index,
    )

    # -------------------------------------------------------------------------
    # STEP 8: DISPLAY RESULTS
    # -------------------------------------------------------------------------

    print(
        "\nTOP 10 GLOBAL SHAP FEATURES: "
    )

    print(
        global_importance_df.head(10).to_string(
            index=False
        )
    )

    print(
        "\nTOP 10 LOCAL SHAP FEATURES: "
    )

    print(
        local_importance_df.head(10).to_string(
            index=False
        )
    )

    # -------------------------------------------------------------------------
    # STEP 9: DISPLAY SAVED REPORT PATHS
    # -------------------------------------------------------------------------

    print(
        "\nSHAP ANALYSIS COMPLETED SUCCESSFULLY."
    )

    print("\nCSV REPORTS: ")

    print(f"GLOBAL IMPORTANCE: {str(global_path).split('stock_forecast_project')[-1]}")

    print(f"SHAP VALUES: {str(shap_values_path).split('stock_forecast_project')[-1]}")

    print(f"LOCAL IMPORTANCE: {str(local_path).split('stock_forecast_project')[-1]}")

    print("\nVISUALIZATIONS: ")

    print(f"GLOBAL SHAP BAR CHART: {str(global_bar_path).split('stock_forecast_project')[-1]}")

    print(f"SHAP BEESWARM CHAT: {str(beeswarm_path).split('stock_forecast_project')[-1]}")

    print(f"LOCAL SHAP WATERFALL CHART: {str(waterfall_path).split('stock_forecast_project')[-1]}")
    print("-" * 100)


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()