"""Data loading, cleaning, and chronological splitting utilities."""

from pathlib import Path
import numpy as np
import pandas as pd


RAW_DATA_PATH = Path("data/raw/PGCB_date_power_demand.xlsx")
PROCESSED_DATA_DIR = Path("data/processed")
CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "cleaned_hourly_demand.csv"


def load_raw_data(filepath: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw PGCB Excel dataset."""
    return pd.read_excel(
        filepath,
        sheet_name="Sheet1",
        engine="openpyxl",
        na_values=["nan", "NaN", "NA", ""],
    )


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean timestamps, duplicates, demand_mw outliers, and short gaps."""
    clean_df = df.drop(columns=["dt_round", "remarks"], errors="ignore").copy()

    # 1. Fix Excel timestamp rounding noise and drop exact duplicate rows
    clean_df["datetime"] = pd.to_datetime(clean_df["datetime"]).dt.round("min")
    clean_df = clean_df.drop_duplicates()

    # 2. Keep only regular hourly (:00) timestamps
    clean_df = clean_df[clean_df["datetime"].dt.minute == 0]

    # 3. Mark physically impossible demand_mw values as NaN BEFORE merging duplicates
    impossible = (clean_df["demand_mw"] < 1000) | (clean_df["demand_mw"] > 25000)
    clean_df.loc[impossible, "demand_mw"] = np.nan

    # 4. Merge any remaining duplicate timestamps into one row per hour
    clean_df = clean_df.groupby("datetime").mean(numeric_only=True).sort_index()

    # 5. Reindex onto a complete 1-hour time grid
    full_range = pd.date_range(clean_df.index.min(), clean_df.index.max(), freq="1h")
    clean_df = clean_df.reindex(full_range)
    clean_df.index.name = "datetime"

    # 6. Local spike filter: flag single-hour typos (>30% off 7-hour centered median)
    neighbour_median = clean_df["demand_mw"].rolling(7, center=True, min_periods=3).median()
    deviation = (clean_df["demand_mw"] - neighbour_median).abs() / neighbour_median
    clean_df.loc[deviation > 0.3, "demand_mw"] = np.nan

    # 7. Interpolate ONLY short gaps (<= 3 consecutive hours); leave longer outages as NaN
    is_missing = clean_df["demand_mw"].isna()
    gap_size = is_missing.groupby((~is_missing).cumsum()).transform("sum")
    short_gap = is_missing & (gap_size <= 3)
    filled = clean_df["demand_mw"].interpolate(method="time", limit_area="inside")
    clean_df.loc[short_gap, "demand_mw"] = filled[short_gap]

    return clean_df


def load_cleaned_data(filepath: Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load the saved cleaned hourly CSV quickly for downstream scripts."""
    return pd.read_csv(filepath, parse_dates=["datetime"], index_col="datetime")


def chronological_split(
    df: pd.DataFrame, test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered DataFrame into train and test sets without shuffling."""
    df_sorted = df.sort_index()
    split_idx = int(len(df_sorted) * (1 - test_size))
    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()
    return train_df, test_df


if __name__ == "__main__":
    print("Loading raw Excel dataset...")
    raw_df = load_raw_data()
    print(f"Raw shape: {raw_df.shape}")

    cleaned_df = clean_data(raw_df)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(CLEANED_DATA_PATH)

    print(f"Cleaned shape: {cleaned_df.shape}")
    print(f"Valid demand_mw: {cleaned_df['demand_mw'].notna().sum()} | Remaining NaN: {cleaned_df['demand_mw'].isna().sum()}")
    print(f"demand_mw range: {cleaned_df['demand_mw'].min():.1f} to {cleaned_df['demand_mw'].max():.1f} MW")
    print(f"Saved to: {CLEANED_DATA_PATH}")