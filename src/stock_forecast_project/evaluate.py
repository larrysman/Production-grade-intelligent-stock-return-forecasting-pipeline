## ====================== EVALUATION ORCHESTRATOR - BENCHMARK EVALUATION HELPER =================== ##

# IMPORT LIBRARIES AND DEPENDENCIES
from stock_forecast_project.metrics import (calculate_metrics)

def evaluate_baseline(
        y_true,
        y_pred
) -> dict:
    """
    EVALUATE BASELINE FORECAST MODEL
    """

    return calculate_metrics(
        y_true=y_true,
        y_pred = y_pred,
    )