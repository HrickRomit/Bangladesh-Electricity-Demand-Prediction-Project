"""Model evaluation utilities for regression metrics and diagnostic plots.

Planned metrics:
- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R^2 (Coefficient of Determination)

Note: Evaluation logic will be implemented alongside `src/train.py`.
"""

from pathlib import Path


RESULTS_DIR = Path("results")


def evaluate_models():
    """Evaluate saved models on the chronological test set and save results.

    TODO: Compute MAE, MSE, RMSE, R^2 and save comparison tables/plots to `results/`.
    """
    raise NotImplementedError("Evaluation will be implemented after model training.")


if __name__ == "__main__":
    print("Evaluation pipeline stub. Complete model training before running evaluation.")
