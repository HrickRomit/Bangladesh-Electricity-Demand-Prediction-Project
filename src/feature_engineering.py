"""Feature engineering utilities for time-series electricity demand prediction.

Note: Features will be designed after inspecting the dataset schema, sampling
interval, and target/predictor relationships during EDA.
"""


def create_time_features(df):
    """Extract calendar/cyclical features from the timestamp column.

    TODO: Implement after verifying timestamp granularity and range in EDA.
    """
    raise NotImplementedError("Complete EDA and preprocessing before feature engineering.")


def create_lag_and_rolling_features(df):
    """Create leakage-free lag and rolling window features.

    TODO: Implement strictly using past observations (shifted prior to rolling).
    """
    raise NotImplementedError("Complete EDA and preprocessing before feature engineering.")
