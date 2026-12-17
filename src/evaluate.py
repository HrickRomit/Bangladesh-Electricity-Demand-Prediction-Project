"""Model evaluation, comparison, and diagnostic plotting for Bangladesh electricity demand.

Evaluates all saved regression models on the chronological test set
(`2023-06-25 22:00:00` to `2025-06-17 12:00:00`) alongside a Naive Persistence
Baseline (`demand_lag_1`), and exports metrics, plots, and error tables to
`results/evaluation/`.
"""

import json
import os
from pathlib import Path

# Ensure Matplotlib has a writable config/cache directory in restricted shells
os.environ.setdefault("MPLCONFIGDIR", str(Path.home() / ".cache" / "matplotlib_eval"))

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
EVAL_DIR = PROJECT_ROOT / "results" / "evaluation"

MODEL_FILES = {
    "Linear Regression": "linear_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
}

MODEL_COLORS = {
    "Linear Regression": "#1f77b4",
    "Random Forest": "#2ca02c",
    "XGBoost": "#ff7f0e",
    "Decision Tree": "#9467bd",
    "Naive Baseline (lag_1)": "#7f7f7f",
}

sns.set_theme(style="whitegrid", context="notebook")


def load_test_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the chronological test features and target series."""
    X_test = pd.read_csv(
        DATA_DIR / "X_test.csv",
        parse_dates=["datetime"],
        index_col="datetime",
    )
    y_test_df = pd.read_csv(
        DATA_DIR / "y_test.csv",
        parse_dates=["datetime"],
        index_col="datetime",
    )
    y_test = y_test_df["demand_mw"]
    return X_test, y_test


def load_models() -> dict[str, object]:
    """Load all trained model artifacts from `models/`."""
    models = {}
    for display_name, filename in MODEL_FILES.items():
        model_path = MODELS_DIR / filename
        models[display_name] = joblib.load(model_path)
    return models


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R^2 for a set of predictions."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)
    return {
        "MAE": round(float(mae), 2),
        "MSE": round(float(mse), 2),
        "RMSE": round(rmse, 2),
        "R2": round(float(r2), 4),
    }


def evaluate_all_models(
    models: dict[str, object],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Generate predictions, compute metrics, and save comparison table."""
    predictions: dict[str, np.ndarray] = {}
    rows = []

    for name, model in models.items():
        y_pred = np.asarray(model.predict(X_test), dtype=float)
        predictions[name] = y_pred
        metrics = compute_metrics(y_test, y_pred)
        rows.append({"Model": name, **metrics})

    # Naive persistence baseline: predict next hour equals previous hour (demand_lag_1)
    naive_name = "Naive Baseline (lag_1)"
    naive_pred = X_test["demand_lag_1"].to_numpy(dtype=float)
    predictions[naive_name] = naive_pred
    rows.append({"Model": naive_name, **compute_metrics(y_test, naive_pred)})

    metrics_df = pd.DataFrame(rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
    metrics_df.to_csv(output_dir / "model_comparison.csv", index=False)
    return metrics_df, predictions


def plot_model_comparison(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    """Save bar charts comparing MAE, RMSE, and R^2 across all models."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    plot_specs = [
        ("MAE", "Mean Absolute Error (MW) — Lower is Better", "{:.2f}"),
        ("RMSE", "Root Mean Squared Error (MW) — Lower is Better", "{:.2f}"),
        ("R2", "Coefficient of Determination (R²) — Higher is Better", "{:.4f}"),
    ]

    models_order = metrics_df["Model"].tolist()
    palette = [MODEL_COLORS.get(m, "#4c72b0") for m in models_order]

    for ax, (col, title, fmt) in zip(axes, plot_specs):
        bars = ax.bar(models_order, metrics_df[col], color=palette, edgecolor="black", linewidth=0.6)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.tick_params(axis="x", rotation=25)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")

        y_max = metrics_df[col].max()
        y_min = metrics_df[col].min()
        if col == "R2":
            ax.set_ylim(max(0.0, y_min - 0.03), min(1.005, y_max + 0.015))
        else:
            ax.set_ylim(0, y_max * 1.18)

        for bar, val in zip(bars, metrics_df[col]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.002 if col == "R2" else y_max * 0.02),
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle(
        "Model Performance Comparison on Chronological Test Set (2023-06 to 2025-06)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_dir / "01_model_comparison_metrics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted_overview(
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    best_model_name: str,
    output_dir: Path,
) -> None:
    """Plot full test-period actual vs. best model predicted demand."""
    fig, ax = plt.subplots(figsize=(15, 5))
    y_pred = predictions[best_model_name]

    ax.plot(y_test.index, y_test.values, label="Actual Demand (MW)", color="#222222", linewidth=0.8, alpha=0.85)
    ax.plot(
        y_test.index,
        y_pred,
        label=f"Predicted ({best_model_name})",
        color=MODEL_COLORS.get(best_model_name, "#1f77b4"),
        linewidth=0.8,
        alpha=0.75,
    )

    ax.set_title(
        f"Full Test Period Overview: Actual vs. {best_model_name} (2023-06 to 2025-06)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Electricity Demand (MW)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(output_dir / "02_actual_vs_predicted_overview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted_heatwave(
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    """Plot a zoomed-in 14-day window around Bangladesh's April 2024 peak heatwave."""
    april_2024 = y_test.loc["2024-04-01":"2024-04-30"]
    peak_ts = april_2024.idxmax() if not april_2024.empty else y_test.idxmax()
    window_start = peak_ts - pd.Timedelta(days=7)
    window_end = peak_ts + pd.Timedelta(days=7)
    mask = (y_test.index >= window_start) & (y_test.index <= window_end)

    y_win = y_test.loc[mask]
    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.plot(y_win.index, y_win.values, label="Actual Demand", color="black", linewidth=2.0, zorder=5)

    for model_name in ["Linear Regression", "Random Forest", "XGBoost", "Decision Tree"]:
        if model_name in predictions:
            ax.plot(
                y_win.index,
                predictions[model_name][mask],
                label=model_name,
                color=MODEL_COLORS[model_name],
                linewidth=1.3,
                alpha=0.85,
                linestyle="--" if model_name != "Linear Regression" else "-",
            )

    ax.annotate(
        f"Peak: {y_win.max():,.0f} MW\n({peak_ts.strftime('%Y-%m-%d %H:%M')})",
        xy=(peak_ts, y_win.max()),
        xytext=(peak_ts - pd.Timedelta(days=2.5), y_win.max() + 300),
        arrowprops={"arrowstyle": "->", "color": "black"},
        fontsize=9,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fff3cd", "edgecolor": "#856404"},
    )

    ax.set_title(
        f"Zoomed 14-Day Window Around April 2024 Heatwave Peak ({window_start.strftime('%Y-%m-%d')} to {window_end.strftime('%Y-%m-%d')})",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Electricity Demand (MW)")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(loc="lower right", ncol=3)
    plt.tight_layout()
    fig.savefig(output_dir / "03_actual_vs_predicted_14day_heatwave.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted_scatter(
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    best_model_name: str,
    best_tree_name: str,
    output_dir: Path,
) -> None:
    """Plot Actual vs. Predicted scatter plots with y=x reference line."""
    models_to_plot = [best_model_name]
    if best_tree_name != best_model_name:
        models_to_plot.append(best_tree_name)

    fig, axes = plt.subplots(1, len(models_to_plot), figsize=(7 * len(models_to_plot), 6))
    if len(models_to_plot) == 1:
        axes = [axes]

    min_val = float(y_test.min()) * 0.97
    max_val = float(y_test.max()) * 1.03

    for ax, name in zip(axes, models_to_plot):
        y_pred = predictions[name]
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        ax.scatter(
            y_test.values,
            y_pred,
            alpha=0.2,
            s=10,
            color=MODEL_COLORS.get(name, "#1f77b4"),
            edgecolors="none",
        )
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.8, label="Perfect Prediction (y = x)")
        ax.set_xlim(min_val, max_val)
        ax.set_ylim(min_val, max_val)
        ax.set_title(f"{name}\nRMSE = {rmse:.2f} MW | R² = {r2:.4f}", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Actual Demand (MW)")
        ax.set_ylabel("Predicted Demand (MW)")
        ax.legend(loc="upper left")

    fig.suptitle("Actual vs. Predicted Demand Scatter Comparison", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_dir / "04_actual_vs_predicted_scatter.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_residual_analysis(
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    best_model_name: str,
    best_tree_name: str,
    output_dir: Path,
) -> None:
    """Plot residual distribution histogram and residuals over time."""
    best_resid = y_test.values - predictions[best_model_name]
    tree_resid = y_test.values - predictions[best_tree_name]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Residual histogram for best model
    sns.histplot(best_resid, bins=60, kde=True, ax=axes[0], color=MODEL_COLORS.get(best_model_name, "#1f77b4"))
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1.5, label="Zero Error")
    axes[0].axvline(best_resid.mean(), color="black", linestyle=":", linewidth=1.5, label=f"Mean = {best_resid.mean():.2f} MW")
    axes[0].set_title(f"Residual Distribution ({best_model_name})", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Residual: Actual - Predicted (MW)")
    axes[0].set_ylabel("Hour Count")
    axes[0].legend()

    # Residuals over time comparing best model vs. best tree model
    if best_tree_name != best_model_name:
        axes[1].plot(
            y_test.index,
            tree_resid,
            label=f"{best_tree_name} Residuals",
            color=MODEL_COLORS.get(best_tree_name, "#2ca02c"),
            alpha=0.55,
            linewidth=0.7,
        )
    axes[1].plot(
        y_test.index,
        best_resid,
        label=f"{best_model_name} Residuals",
        color=MODEL_COLORS.get(best_model_name, "#1f77b4"),
        alpha=0.7,
        linewidth=0.7,
    )
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1.2)
    axes[1].set_title("Residuals Over Time (Positive = Underprediction)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Residual (MW)")
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[1].legend(loc="upper left")

    plt.tight_layout()
    fig.savefig(output_dir / "05_residual_distribution_and_timeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_error_by_hour_and_weekday(
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    best_model_name: str,
    output_dir: Path,
) -> None:
    """Plot MAE grouped by hour of day and day of week (noting Fri-Sat weekend)."""
    abs_err = np.abs(y_test.values - predictions[best_model_name])
    err_df = pd.DataFrame(
        {
            "abs_error": abs_err,
            "hour": y_test.index.hour,
            "dayofweek": y_test.index.day_of_week,
        },
        index=y_test.index,
    )

    hourly_mae = err_df.groupby("hour")["abs_error"].mean()
    # Order Sunday -> Saturday to match Bangladesh's Sun-Thu workweek & Fri-Sat weekend
    bd_order = [6, 0, 1, 2, 3, 4, 5]
    bd_labels = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri\n(Wknd)", "Sat\n(Wknd)"]
    dow_mae = err_df.groupby("dayofweek")["abs_error"].mean().reindex(bd_order)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Hour of day MAE
    axes[0].bar(hourly_mae.index, hourly_mae.values, color="#1f77b4", edgecolor="black", linewidth=0.5)
    axes[0].set_title(f"MAE by Hour of Day ({best_model_name})", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Hour of Day (0–23)")
    axes[0].set_ylabel("Mean Absolute Error (MW)")
    axes[0].set_xticks(range(0, 24, 2))

    # Day of week MAE (Bangladesh Fri-Sat weekend highlighted)
    dow_colors = ["#ff7f0e" if d in (4, 5) else "#1f77b4" for d in bd_order]
    bars = axes[1].bar(bd_labels, dow_mae.values, color=dow_colors, edgecolor="black", linewidth=0.5)
    axes[1].set_title(
        f"MAE by Day of Week — Bangladesh Fri–Sat Weekend ({best_model_name})",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].set_xlabel("Day of Week (Orange = Bangladesh Weekend)")
    axes[1].set_ylabel("Mean Absolute Error (MW)")
    axes[1].set_ylim(0, dow_mae.max() * 1.15)
    for bar, val in zip(bars, dow_mae.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + dow_mae.max() * 0.02, f"{val:.1f}", ha="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(output_dir / "06_error_by_hour_and_weekday.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def export_top_errors(
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    best_model_name: str,
    output_dir: Path,
    top_n: int = 10,
) -> pd.DataFrame:
    """Export the top N largest absolute error timestamps for error commentary."""
    y_pred = predictions[best_model_name]
    err_df = pd.DataFrame(
        {
            "actual_mw": y_test.values,
            "predicted_mw": np.round(y_pred, 2),
            "residual_mw": np.round(y_test.values - y_pred, 2),
            "abs_error_mw": np.round(np.abs(y_test.values - y_pred), 2),
            "hour": y_test.index.hour,
            "day_of_week": y_test.index.day_name(),
            "is_bd_weekend": y_test.index.day_of_week.isin([4, 5]),
        },
        index=y_test.index,
    )
    top_errors = err_df.sort_values("abs_error_mw", ascending=False).head(top_n)
    top_errors.to_csv(output_dir / "top_10_largest_errors.csv")
    return top_errors


def plot_feature_importance(
    models: dict[str, object],
    feature_names: list[str],
    output_dir: Path,
    top_k: int = 15,
) -> None:
    """Plot top 15 feature importances for Random Forest, XGBoost, and Linear Regression."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))

    rf_imp = pd.Series(models["Random Forest"].feature_importances_, index=feature_names).nlargest(top_k).sort_values()
    xgb_imp = pd.Series(models["XGBoost"].feature_importances_, index=feature_names).nlargest(top_k).sort_values()
    lr_coefs = np.abs(models["Linear Regression"][-1].coef_)
    lr_imp = pd.Series(lr_coefs, index=feature_names).nlargest(top_k).sort_values()

    panels = [
        (axes[0], rf_imp, "Random Forest (Top 15 Importance)", "Gini Importance", MODEL_COLORS["Random Forest"]),
        (axes[1], xgb_imp, "XGBoost (Top 15 Importance)", "Gain Importance", MODEL_COLORS["XGBoost"]),
        (axes[2], lr_imp, "Linear Regression (Top 15 |Std Coef|)", "Absolute Standardized Coefficient", MODEL_COLORS["Linear Regression"]),
    ]

    for ax, series, title, xlabel, color in panels:
        ax.barh(series.index, series.values, color=color, edgecolor="black", linewidth=0.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel)

    fig.suptitle("Feature Importance Comparison Across Models", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_dir / "07_feature_importance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate_models() -> None:
    """Run the complete Member 3 evaluation pipeline."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading test split and trained models...")
    X_test, y_test = load_test_data()
    models = load_models()

    metrics_df, predictions = evaluate_all_models(models, X_test, y_test, EVAL_DIR)
    print("\n=== Model Evaluation Results (Sorted by RMSE) ===")
    print(metrics_df.to_string(index=False))

    ml_only = metrics_df[~metrics_df["Model"].str.startswith("Naive")]
    best_model_name = ml_only.iloc[0]["Model"]
    tree_models = ml_only[ml_only["Model"].isin(["Decision Tree", "Random Forest", "XGBoost"])]
    best_tree_name = tree_models.iloc[0]["Model"]

    print(f"\nBest overall model: {best_model_name}")
    print(f"Best tree-based model: {best_tree_name}")

    plot_model_comparison(metrics_df, EVAL_DIR)
    plot_actual_vs_predicted_overview(y_test, predictions, best_model_name, EVAL_DIR)
    plot_actual_vs_predicted_heatwave(y_test, predictions, EVAL_DIR)
    plot_actual_vs_predicted_scatter(y_test, predictions, best_model_name, best_tree_name, EVAL_DIR)
    plot_residual_analysis(y_test, predictions, best_model_name, best_tree_name, EVAL_DIR)
    plot_error_by_hour_and_weekday(y_test, predictions, best_model_name, EVAL_DIR)
    top_errors = export_top_errors(y_test, predictions, best_model_name, EVAL_DIR, top_n=10)
    plot_feature_importance(models, list(X_test.columns), EVAL_DIR, top_k=15)

    print(f"\n=== Top 10 Largest Errors ({best_model_name}) ===")
    print(top_errors.to_string())
    print(f"\nAll evaluation artifacts saved to: {EVAL_DIR}")


if __name__ == "__main__":
    evaluate_models()
