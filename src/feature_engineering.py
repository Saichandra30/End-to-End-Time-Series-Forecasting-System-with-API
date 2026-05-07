"""
feature_engineering.py
======================
Transforms a weekly sales ``pd.Series`` (DatetimeIndex, W-MON frequency)
into a modelling-ready ``pd.DataFrame`` with lag, rolling-statistics,
calendar, and holiday features.

Public API
----------
  make_features(series)          → pd.DataFrame  (features + target 'y')
  train_val_split(df, val_weeks) → (train_df, val_df)
  FEATURE_COLS                   → list[str]      all feature column names
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import holidays
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# US public-holiday calendar (lazy-initialised once per process)
# ---------------------------------------------------------------------------
_US_HOLIDAYS: holidays.HolidayBase | None = None


def _get_us_holidays() -> holidays.HolidayBase:
    """Return a cached US-holidays instance spanning a wide year range."""
    global _US_HOLIDAYS
    if _US_HOLIDAYS is None:
        _US_HOLIDAYS = holidays.US(years=range(2000, 2035))
    return _US_HOLIDAYS


# ---------------------------------------------------------------------------
# Feature builders
# ---------------------------------------------------------------------------
def _add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lag features (shift is in *weeks* because the index is W-MON).

      lag_1d   → 1-week shift   (≈ 7 days)
      lag_7d   → 1-week shift   (≈ 7 days, same semantics on weekly data)
      lag_30d  → 4-week shift   (≈ 30 days)
    """
    df["lag_1d"] = df["y"].shift(1)
    df["lag_7d"] = df["y"].shift(1)
    df["lag_30d"] = df["y"].shift(4)
    return df


def _add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rolling mean / std over 4-, 8-, and 12-week windows.

    The base series is ``shift(1)`` so that each row's rolling
    statistics are computed only from *prior* weeks (no data leakage).
    """
    shifted = df["y"].shift(1)

    for window in (4, 8, 12):
        suffix = f"{window}w"
        df[f"roll_mean_{suffix}"] = shifted.rolling(window=window, min_periods=1).mean()
        df[f"roll_std_{suffix}"] = shifted.rolling(window=window, min_periods=1).std()

    return df


def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract calendar attributes from the DatetimeIndex."""
    idx = df.index
    df["week_of_year"] = idx.isocalendar().week.astype(int)
    df["month"] = idx.month
    df["quarter"] = idx.quarter
    df["day_of_week"] = idx.dayofweek          # Monday=0 … Sunday=6
    df["year"] = idx.year
    return df


def _add_holiday_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Binary flag: 1 if *any* day within ±3 days of the index date
    falls on a US public holiday, else 0.
    """
    us_hols = _get_us_holidays()

    flags: List[int] = []
    for dt in df.index:
        window = pd.date_range(dt - pd.Timedelta(days=3),
                               dt + pd.Timedelta(days=3),
                               freq="D")
        flag = int(any(d in us_hols for d in window))
        flags.append(flag)

    df["holiday_flag"] = flags
    return df


# ---------------------------------------------------------------------------
# Canonical feature-column list (excludes target 'y')
# ---------------------------------------------------------------------------
FEATURE_COLS: List[str] = [
    # Lag features
    "lag_1d",
    "lag_7d",
    "lag_30d",
    # Rolling statistics
    "roll_mean_4w",
    "roll_mean_8w",
    "roll_mean_12w",
    "roll_std_4w",
    "roll_std_8w",
    "roll_std_12w",
    # Calendar features
    "week_of_year",
    "month",
    "quarter",
    "day_of_week",
    "year",
    # Holiday flag
    "holiday_flag",
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def make_features(series: pd.Series) -> pd.DataFrame:
    """
    Build a feature matrix from a weekly sales series.

    Parameters
    ----------
    series : pd.Series
        Weekly sales values with a ``DatetimeIndex`` (W-MON frequency).

    Returns
    -------
    pd.DataFrame
        Columns = ``FEATURE_COLS`` + ``'y'``.
        Rows with any remaining NaN are dropped.
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("series must have a DatetimeIndex.")

    df = pd.DataFrame({"y": series})

    df = _add_lag_features(df)
    df = _add_rolling_features(df)
    df = _add_calendar_features(df)
    df = _add_holiday_flag(df)

    n_before = len(df)
    df = df.dropna()
    n_dropped = n_before - len(df)

    logger.info(
        "make_features: %d rows → %d rows (%d dropped due to NaN).",
        n_before,
        len(df),
        n_dropped,
    )
    return df


def train_val_split(
    df: pd.DataFrame,
    val_weeks: int = 8,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Temporal train / validation split — **no shuffling**.

    Parameters
    ----------
    df : pd.DataFrame
        Output of :func:`make_features` (sorted by DatetimeIndex).
    val_weeks : int, default 8
        Number of trailing rows to reserve for validation.

    Returns
    -------
    (train_df, val_df)
        Two DataFrames; ``val_df`` contains the last *val_weeks* rows.
    """
    if val_weeks <= 0:
        raise ValueError("val_weeks must be a positive integer.")
    if val_weeks >= len(df):
        raise ValueError(
            f"val_weeks ({val_weeks}) must be less than the number of "
            f"available rows ({len(df)})."
        )

    split_idx = len(df) - val_weeks
    train_df = df.iloc[:split_idx].copy()
    val_df = df.iloc[split_idx:].copy()

    logger.info(
        "train_val_split: train %d rows [%s → %s], val %d rows [%s → %s].",
        len(train_df),
        train_df.index.min().date(),
        train_df.index.max().date(),
        len(val_df),
        val_df.index.min().date(),
        val_df.index.max().date(),
    )
    return train_df, val_df
