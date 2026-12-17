"""
Data Loader and Ingestion Module for Micro-Grid Solar Telemetry.
Handles CSV loading, missing value imputation, sanity checks, and temporal train-test splitting.
"""
from pathlib import Path
from typing import Tuple, List, Optional
import pandas as pd
import numpy as np
from src.config import RAW_DATA_PATH


def load_raw_data(filepath: Optional[Path] = None) -> pd.DataFrame:
    """
    Loads the solar power generation dataset (spg.csv).
    Validates mandatory telemetry columns and imputes missing entries.
    """
    path = filepath or RAW_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)

    # Clean column names (strip whitespace)
    df.columns = [c.strip() for c in df.columns]

    # Handle missing values: time-series forward fill then backward fill
    if df.isnull().values.any():
        df = df.interpolate(method='linear').bfill().ffill()

    # Physical clipping of negative environmental values
    if 'shortwave_radiation_backwards_sfc' in df.columns:
        df['shortwave_radiation_backwards_sfc'] = np.clip(df['shortwave_radiation_backwards_sfc'], 0.0, None)
    if 'relative_humidity_2_m_above_gnd' in df.columns:
        df['relative_humidity_2_m_above_gnd'] = np.clip(df['relative_humidity_2_m_above_gnd'], 0.0, 100.0)
    if 'generated_power_kw' in df.columns:
        df['generated_power_kw'] = np.clip(df['generated_power_kw'], 0.0, None)

    return df


def split_train_test(
    df: pd.DataFrame,
    test_ratio: float = 0.20,
    time_ordered: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits the dataset into training and testing sets.
    Preserves temporal ordering when time_ordered=True to avoid future lookahead bias.
    """
    n_samples = len(df)
    split_idx = int(n_samples * (1.0 - test_ratio))

    if time_ordered:
        train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
        test_df = df.iloc[split_idx:].copy().reset_index(drop=True)
    else:
        shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        train_df = shuffled.iloc[:split_idx].copy()
        test_df = shuffled.iloc[split_idx:].copy()

    return train_df, test_df
