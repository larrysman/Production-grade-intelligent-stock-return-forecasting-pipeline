# =============== HELPER FUNCTIONS FOR MODEL TRAINING ========================= #

"""
MODEL UTILITIES
- SHARED UTILITIES USED ACROSS ALL FORECASTING MODELS
"""

# IMPORT LIBRARIES AND DEPENDENCIES
from pathlib import Path
import joblib
import pandas as pd


# =============================================================================
# PROJECT PATHS
# =============================================================================

try:
    PROJECT_ROOT = (Path(__file__).resolve().parent.parent.parent)
except NameError:
    PROJECT_ROOT = (Path.cwd().parent)

# EACH DIRECTORY
DATA_DIR = (PROJECT_ROOT/"data")
CACHE_DIR = (DATA_DIR/"cache")
FEATURES_DIR = (DATA_DIR/"features")

MODELS_DIR = (PROJECT_ROOT/"models")

REPORTS_DIR = (PROJECT_ROOT/"reports")
RESULTS_DIR = (REPORTS_DIR/"results")

for directory in [
    CACHE_DIR,
    FEATURES_DIR,
    MODELS_DIR,
    RESULTS_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# =============================================================================
# PROJECT TARGET COLUMN
# =============================================================================

TARGET_COLUMN = (
    "next_day_return"
)


# =============================================================================
# FEATURE CONFIGURATION
# =============================================================================

FEATURE_COLUMNS = [

    # PRICE FEATURES
    "adj_close",
    "close",
    "high",
    "low",
    "open",

    # VOLUME
    "volume",

    # RETURN FEATURES
    "log_stock_return",

    # LAG FEATURES
    "stock_return_lag_1",
    "stock_return_lag_2",
    "stock_return_lag_3",
    "stock_return_lag_5",
    "stock_return_lag_10",

    # ROLLING STATISTICS
    "rolling_mean_5",
    "rolling_std_5",

    "rolling_mean_10",
    "rolling_std_10",

    "rolling_mean_20",
    "rolling_std_20",

    # TECHNICAL INDICATORS
    "rsi_indicator",
    "macd_indicator",
]


# =============================================================================
# FEATURE AND TARGET SPLIT
# =============================================================================

def splitting_df_into_features_target(
    df: pd.DataFrame
):
    """
    SPLIT DATAFRAME INTO FEATURE MATRIX AND TARGET.
    """

    X = df[
        FEATURE_COLUMNS
    ].copy()

    y = df[
        TARGET_COLUMN
    ].copy()

    return X, y


# =============================================================================
# TRAIN-TEST SPLIT - TIME SERIES TRAIN TEST SPLIT STRATEGY
# =============================================================================

def time_series_train_test_split(
    df: pd.DataFrame,
    train_size: float = 0.80
):
    """
    TIME ORDERED SPLIT
    """
    split_idx = int(len(df) * train_size)

    train_df = (
        df.iloc[:split_idx]
        .copy()
    )

    test_df = (
        df.iloc[split_idx:]
        .copy()
    )

    return (train_df, test_df)


# =============================================================================
# SAVING THE TRAINED MODELS
# =============================================================================
def save_trained_model(
    model,
    model_name: str,
    version: str
) -> Path:
    """
    SAVE TRAINED MODEL
    """
    # VALIDATION
    if not version:
        raise ValueError("VERSION CANNOT BE EMPTY")

    clean_model_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    model_dir = (MODELS_DIR/clean_model_name)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = (model_dir/f"{model_name}_model_{version}.pkl")

    joblib.dump(
        model,
        model_path
    )

    return model_path


# =============================================================================
# LOADING THE SAVED TRAINED MODELS
# =============================================================================

def load_trained_model(
    model_name: str,
    version: str
):
    """
    LOADING THE TRAINED MODEL
    """

    clean_model_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    model_path = (MODELS_DIR/clean_model_name/f"{clean_model_name}_model_{version}.pkl")

    return joblib.load(model_path)


# =============================================================================
# SAVE METRICS
# =============================================================================

def save_model_metrics(
    metrics: dict,
    ticker: str,
    model_name: str,
    version: str
):
    """
    SAVE MODEL EVALUATION METRICS.

    Parameters
    ----------
    metrics : dict
        DICTIONARY CONTAINING MODEL METRICS

    ticker : str
        STOCK TICKER SYMBOL

    model_name : str
        MODEL NAME

    version : str
        MODEL VERSION

    Returns
    -------
    Path
        PATH TO SAVED METRICS FILE
    """

    if not version:
        raise ValueError(
            "VERSION CANNOT BE EMPTY"
        )

    safe_ticker = ticker.upper()

    safe_model_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    metrics_path = (
        RESULTS_DIR
        /(
            f"{safe_ticker}_"
            f"{safe_model_name}_"
            f"{version}.csv"
        )
    )

    metrics_df = pd.DataFrame([metrics])

    # SAVE METRICS TO CSV
    metrics_df.to_csv(
        metrics_path,
        index=False,
    )

    return metrics_path






































from pathlib import Path
import joblib
import pandas as pd


# =============================================================================
# FEATURE CONFIGURATION
# =============================================================================

FEATURE_COLUMNS = [
    "return",
    "log_return",

    "return_lag_1",
    "return_lag_2",
    "return_lag_3",
    "return_lag_5",
    "return_lag_10",

    "rolling_mean_5",
    "rolling_mean_10",
    "rolling_mean_20",

    "rolling_std_5",
    "rolling_std_10",
    "rolling_std_20",

    "rsi",
    "macd",

    "volume",
]

TARGET_COLUMN = "target"


# =============================================================================
# FEATURE/TARGET SPLIT
# =============================================================================

def split_features_target(
    df: pd.DataFrame,
):
    """
    Split dataframe into features (X)
    and target (y).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    tuple
        (X, y)
    """

    X = df[FEATURE_COLUMNS].copy()

    y = df[TARGET_COLUMN].copy()

    return X, y


# =============================================================================
# TIME-SERIES TRAIN TEST SPLIT
# =============================================================================

def time_series_train_test_split(
    df: pd.DataFrame,
    train_size: float = 0.8,
):
    """
    Chronological train-test split.

    Parameters
    ----------
    df : pd.DataFrame

    train_size : float
        Fraction of observations used
        for training.

    Returns
    -------
    tuple
        train_df, test_df
    """

    split_index = int(
        len(df) * train_size
    )

    train_df = df.iloc[:split_index]

    test_df = df.iloc[split_index:]

    return train_df, test_df


# =============================================================================
# SAVE MODEL
# =============================================================================

def save_model(
    model,
    model_dir: Path,
    filename: str = "model.pkl",
):
    """
    Save model to disk.

    Parameters
    ----------
    model : sklearn-compatible model

    model_dir : Path

    filename : str
    """

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    filepath = (
        model_dir / filename
    )

    joblib.dump(
        model,
        filepath,
    )

    return filepath


# =============================================================================
# LOAD MODEL
# =============================================================================

def load_model(
    model_path: Path,
):
    """
    Load saved model.

    Parameters
    ----------
    model_path : Path

    Returns
    -------
    Trained model
    """

    return joblib.load(
        model_path
    )


# =============================================================================
# SAVE METRICS
# =============================================================================

def save_metrics(
    metrics: dict,
    output_file: Path,
):
    """
    Save metrics dictionary as CSV.

    Parameters
    ----------
    metrics : dict

    output_file : Path
    """

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_df = pd.DataFrame(
        [metrics]
    )

    metrics_df.to_csv(
        output_file,
        index=False,
    )

    return output_file