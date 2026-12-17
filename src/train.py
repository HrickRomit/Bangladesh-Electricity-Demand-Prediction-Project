"""Model training and hyperparameter tuning pipeline (Member 1).

Trains four regression models for 1-hour-ahead Bangladesh electricity demand
prediction using a strictly chronological 80/20 train-test split and
TimeSeriesSplit cross-validation on the training set only (zero test leakage).

Models:
1. Linear Regression (with StandardScaler inside a Pipeline)
2. Decision Tree Regressor (tuned with GridSearchCV)
3. Random Forest Regressor (tuned with RandomizedSearchCV)
4. XGBoost Regressor (tuned with RandomizedSearchCV)

Outputs saved for Member 3 (evaluation):
- models/linear_regression.joblib
- models/decision_tree.joblib
- models/random_forest.joblib
- models/xgboost.joblib
- models/training_summary.json
- data/processed/X_test.csv
- data/processed/y_test.csv
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    TimeSeriesSplit,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

try:
    from src.feature_engineering import (
        FEATURES_DATA_PATH,
        TARGET_COL,
        build_features,
    )
    from src.preprocessing import (
        PROCESSED_DATA_DIR,
        chronological_split,
        load_cleaned_data,
    )
except ImportError:
    from feature_engineering import (
        FEATURES_DATA_PATH,
        TARGET_COL,
        build_features,
    )
    from preprocessing import (
        PROCESSED_DATA_DIR,
        chronological_split,
        load_cleaned_data,
    )


MODELS_DIR = Path("models")
X_TEST_PATH = PROCESSED_DATA_DIR / "X_test.csv"
Y_TEST_PATH = PROCESSED_DATA_DIR / "y_test.csv"
SUMMARY_PATH = MODELS_DIR / "training_summary.json"

TEST_SIZE = 0.2
RANDOM_STATE = 42
N_CV_SPLITS = 3
SCORING = "neg_root_mean_squared_error"


def load_or_build_features() -> pd.DataFrame:
    """Load engineered features CSV, or build it from cleaned hourly data if missing."""
    if FEATURES_DATA_PATH.exists():
        return pd.read_csv(FEATURES_DATA_PATH, parse_dates=["datetime"], index_col="datetime")

    print("engineered_features.csv not found; building features from cleaned dataset...")
    cleaned = load_cleaned_data()
    features_df = build_features(cleaned)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(FEATURES_DATA_PATH)
    return features_df


def save_test_split(X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """Save the untouched chronological test set for Member 3's evaluation."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    X_test.to_csv(X_TEST_PATH)
    y_test.to_frame(name=TARGET_COL).to_csv(Y_TEST_PATH)


def train_and_tune_models(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[dict, dict]:
    """Train all four models using TimeSeriesSplit CV strictly on X_train."""
    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)
    fitted_models: dict = {}
    cv_results: dict = {}

    # 1. Linear Regression (scaled inside Pipeline to prevent leakage across folds)
    print("\n[1/4] Training Linear Regression (baseline)...")
    t0 = time.perf_counter()
    lr_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )
    lr_scores = cross_val_score(lr_pipeline, X_train, y_train, cv=tscv, scoring=SCORING, n_jobs=-1)
    lr_pipeline.fit(X_train, y_train)
    lr_rmse = float(-np.mean(lr_scores))
    fitted_models["linear_regression"] = lr_pipeline
    cv_results["linear_regression"] = {
        "cv_rmse_mean": round(lr_rmse, 2),
        "cv_rmse_folds": [round(float(-s), 2) for s in lr_scores],
        "best_params": {"scaler": "StandardScaler"},
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    print(f"      CV RMSE: {lr_rmse:.2f} MW ({cv_results['linear_regression']['train_seconds']}s)")

    # 2. Decision Tree Regressor
    print("\n[2/4] Tuning Decision Tree Regressor (GridSearchCV)...")
    t0 = time.perf_counter()
    dt_grid = GridSearchCV(
        estimator=DecisionTreeRegressor(random_state=RANDOM_STATE),
        param_grid={
            "max_depth": [6, 10, 14, 18],
            "min_samples_leaf": [5, 10, 20],
            "min_samples_split": [10, 20],
        },
        cv=tscv,
        scoring=SCORING,
        n_jobs=-1,
        refit=True,
    )
    dt_grid.fit(X_train, y_train)
    dt_rmse = float(-dt_grid.best_score_)
    fitted_models["decision_tree"] = dt_grid.best_estimator_
    cv_results["decision_tree"] = {
        "cv_rmse_mean": round(dt_rmse, 2),
        "best_params": dt_grid.best_params_,
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    print(f"      CV RMSE: {dt_rmse:.2f} MW | Best: {dt_grid.best_params_} ({cv_results['decision_tree']['train_seconds']}s)")

    # 3. Random Forest Regressor (max_depth capped to avoid overfitting & huge .joblib files)
    print("\n[3/4] Tuning Random Forest Regressor (RandomizedSearchCV)...")
    t0 = time.perf_counter()
    rf_search = RandomizedSearchCV(
        estimator=RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions={
            "n_estimators": [100, 150],
            "max_depth": [10, 14, 18],
            "min_samples_leaf": [4, 8, 12],
            "max_features": ["sqrt", 0.6, 0.8],
        },
        n_iter=6,
        cv=tscv,
        scoring=SCORING,
        random_state=RANDOM_STATE,
        n_jobs=1,  # RandomForest itself uses all cores via n_jobs=-1
        refit=True,
    )
    rf_search.fit(X_train, y_train)
    rf_rmse = float(-rf_search.best_score_)
    fitted_models["random_forest"] = rf_search.best_estimator_
    cv_results["random_forest"] = {
        "cv_rmse_mean": round(rf_rmse, 2),
        "best_params": rf_search.best_params_,
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    print(f"      CV RMSE: {rf_rmse:.2f} MW | Best: {rf_search.best_params_} ({cv_results['random_forest']['train_seconds']}s)")

    # 4. XGBoost Regressor
    print("\n[4/4] Tuning XGBoost Regressor (RandomizedSearchCV)...")
    t0 = time.perf_counter()
    xgb_search = RandomizedSearchCV(
        estimator=XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        param_distributions={
            "n_estimators": [200, 350, 500],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [4, 6, 8],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
        },
        n_iter=10,
        cv=tscv,
        scoring=SCORING,
        random_state=RANDOM_STATE,
        n_jobs=1,  # XGBoost itself uses all cores via n_jobs=-1
        refit=True,
    )
    xgb_search.fit(X_train, y_train)
    xgb_rmse = float(-xgb_search.best_score_)
    fitted_models["xgboost"] = xgb_search.best_estimator_
    cv_results["xgboost"] = {
        "cv_rmse_mean": round(xgb_rmse, 2),
        "best_params": xgb_search.best_params_,
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    print(f"      CV RMSE: {xgb_rmse:.2f} MW | Best: {xgb_search.best_params_} ({cv_results['xgboost']['train_seconds']}s)")

    return fitted_models, cv_results


def train_models() -> dict:
    """Run the full chronological split, training, tuning, and artifact saving pipeline."""
    df = load_or_build_features()
    train_df, test_df = chronological_split(df, test_size=TEST_SIZE)

    feature_cols = [c for c in df.columns if c != TARGET_COL]
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    # Assert strict chronological ordering (zero overlap / leakage)
    assert X_train.index.max() < X_test.index.min(), "Train/test chronological overlap detected!"

    print(f"Dataset shape: {df.shape} | Features: {len(feature_cols)}")
    print(f"Train split:   {len(train_df):,} rows ({train_df.index.min()} -> {train_df.index.max()})")
    print(f"Test split:    {len(test_df):,} rows ({test_df.index.min()} -> {test_df.index.max()}) [UNTOUCHED]")

    # Save untouched test split for Member 3
    save_test_split(X_test, y_test)
    print(f"Saved untouched test split to {X_TEST_PATH} and {Y_TEST_PATH}")

    # Train and tune strictly on training data
    fitted_models, cv_results = train_and_tune_models(X_train, y_train)

    # Save compressed models to models/
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    saved_files = {}
    print("\nSaving trained models...")
    for name, model in fitted_models.items():
        path = MODELS_DIR / f"{name}.joblib"
        joblib.dump(model, path, compress=3)
        size_mb = round(path.stat().st_size / (1024 * 1024), 2)
        saved_files[name] = {"path": str(path), "size_mb": size_mb}
        print(f"  - {path} ({size_mb:.2f} MB)")

    summary = {
        "forecast_horizon": "1-hour-ahead",
        "target_col": TARGET_COL,
        "feature_count": len(feature_cols),
        "feature_cols": feature_cols,
        "test_size": TEST_SIZE,
        "cv_strategy": f"TimeSeriesSplit(n_splits={N_CV_SPLITS})",
        "train_rows": len(train_df),
        "train_start": str(train_df.index.min()),
        "train_end": str(train_df.index.max()),
        "test_rows": len(test_df),
        "test_start": str(test_df.index.min()),
        "test_end": str(test_df.index.max()),
        "models": cv_results,
        "saved_files": saved_files,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved training summary to {SUMMARY_PATH}")
    print("Training complete! Test set remains untouched for Member 3's evaluation.")
    return summary


if __name__ == "__main__":
    train_models()
