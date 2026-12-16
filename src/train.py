"""Model training pipeline for Bangladesh Electricity Demand Prediction.

Planned models:
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor

Note: Models are not implemented yet. Complete EDA, preprocessing, and
feature engineering first.
"""

from pathlib import Path


MODELS_DIR = Path("models")


def train_models():
    """Train all planned regression models on the chronologically split training set.

    TODO: Implement training pipeline and save trained artifacts to `models/`.
    """
    raise NotImplementedError("Model training will be implemented after feature engineering.")


if __name__ == "__main__":
    print("Training pipeline stub. Complete EDA and preprocessing before running training.")
