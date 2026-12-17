"""Feature engineering utilities for 1-hour-ahead electricity demand prediction.

Forecasting setup:
- Target: `demand_mw` at timestamp `t`.
- Allowed inputs: calendar features of `t` and strictly PAST `demand_mw` values
  (`t - 1`, `t - 2`, ...). Same-hour generation, load shedding, fuel mix, and
  import columns are excluded to prevent data leakage.
"""

from pathlib import Path
import numpy as np
import pandas as pd

try:
    from src.preprocessing import CLEANED_DATA_PATH, PROCESSED_DATA_DIR, load_cleaned_data
except ImportError:
    from preprocessing import CLEANED_DATA_PATH, PROCESSED_DATA_DIR, load_cleaned_data


TARGET_COL = "demand_mw"
FEATURES_DATA_PATH = PROCESSED_DATA_DIR / "engineered_features.csv"


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract calendar and cyclical features from a DatetimeIndex.

    Uses the Bangladesh workweek calendar (Friday & Saturday weekend).
    """
    out = df.copy()
    idx = out.index

    out["hour"] = idx.hour
    out["dayofweek"] = idx.day_of_week  # 0=Monday ... 6=Sunday
    out["month"] = idx.month
    out["dayofyear"] = idx.day_of_year
    out["year"] = idx.year

    # Bangladesh weekend: Friday (4) and Saturday (5)
    out["is_weekend"] = idx.day_of_week.isin([4, 5]).astype(int)
    # Friday drops more sharply than Saturday (partial holiday) in EDA
    out["is_friday"] = (idx.day_of_week == 4).astype(int)

    # Cyclical encodings (especially helpful for Linear Regression)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7.0)

    return out


def create_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly leakage-free lag, difference, and rolling features.

    Assumes `df` is sorted on a regular 1-hour DatetimeIndex BEFORE any missing
    rows are dropped, so `shift(k)` always equals exactly `k` hours earlier.
    """
    out = df.copy()
    series = out[TARGET_COL]

    # Lagged demand values (strictly past)
    for lag in (1, 2, 3, 24, 48, 168):
        out[f"demand_lag_{lag}"] = series.shift(lag)

    # Short-term ramp/change features using only past values
    out["demand_diff_1h"] = series.shift(1) - series.shift(2)
    out["demand_diff_24h"] = series.shift(1) - series.shift(25)

    # Rolling statistics computed AFTER shift(1) so target `t` never leaks in
    past_only = series.shift(1)
    for window in (3, 24, 168):
        min_periods = window if window <= 24 else 24 * 5  # allow small gaps inside 7-day window
        out[f"demand_roll_mean_{window}h"] = past_only.rolling(window, min_periods=min_periods).mean()
        out[f"demand_roll_std_{window}h"] = past_only.rolling(window, min_periods=min_periods).std()

    return out


def build_features(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Build the complete leakage-free modeling DataFrame from cleaned hourly data."""
    if not isinstance(cleaned_df.index, pd.DatetimeIndex):
        raise ValueError("Input DataFrame must have a DatetimeIndex.")

    # Keep ONLY the target column so same-hour generation/fuel columns cannot leak in
    df = cleaned_df[[TARGET_COL]].sort_index().copy()

    # Enforce regular 1-hour grid so shifts always represent exact hours
    full_range = pd.date_range(df.index.min(), df.index.max(), freq="1h")
    df = df.reindex(full_range)
    df.index.name = "datetime"

    df = create_time_features(df)
    df = create_lag_and_rolling_features(df)

    # Drop warmup rows and rows with missing target or required lag values
    df = df.dropna()
    return df


if __name__ == "__main__":
    print(f"Loading cleaned hourly dataset from {CLEANED_DATA_PATH}...")
    cleaned = load_cleaned_data(CLEANED_DATA_PATH)
    features_df = build_features(cleaned)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(FEATURES_DATA_PATH)

    feature_cols = [c for c in features_df.columns if c != TARGET_COL]
    print(f"Engineered shape: {features_df.shape}")
    print(f"Feature count: {len(feature_cols)} | Target: {TARGET_COL}")
    print(f"Date range: {features_df.index.min()} -> {features_df.index.max()}")
    print(f"Remaining NaNs: {int(features_df.isna().sum().sum())}")
    print(f"Features: {feature_cols}")
    print(f"Saved to: {FEATURES_DATA_PATH}")
