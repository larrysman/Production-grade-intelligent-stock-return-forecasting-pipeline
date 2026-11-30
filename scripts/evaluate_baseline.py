# ================ EVALUATE BASELINE PIPELINE ================= #

"""
DISPLAY BASELINE RESULTS.
"""

# IMPORT LIBRARIES
from pathlib import Path
import pandas as pd

# FOLDER PATH
try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except NameError:
    PROJECT_ROOT = Path.cwd().parent

RESULTS_DIR = (
    PROJECT_ROOT
    /"reports"
    /"results"
)


# ========== EVALUATION FUNCTIONS ================== #
def main():

    metric_files = list(
        RESULTS_DIR.glob(
            "*_baseline_metrics.csv"
        )
    )

    if not metric_files:
        raise FileNotFoundError(
            "NO BASELINE METRICS FOUND"
        )

    for file in metric_files:

        print(
            f"\nRESULTS: {file.name}"
        )

        print(
            pd.read_csv(file)
        )


if __name__ == "__main__":
    main()