## =================== METRICS EVALUATION ================ ##

"""
MODEL EVALUATION METRICS
"""

# IMPORT LIBRARIES
import numpy as np
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)

def calculate_metrics(
    y_true,
    y_pred,
) -> dict:
    """
    CALCULATE FORECASTING METRICS

    Parameters
    --------------
    y_true: Array like - Actual values.

    y_pred: Array like - Predicted values

    Returns
    -------------
    dict: Dictionary of evaluation metrics
    """

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    direction_accuracy = (
        (
            np.sign(y_true)
            ==
            np.sign(y_pred)
        )
        .mean()
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "direction_accuracy": (
            direction_accuracy
        )
    }