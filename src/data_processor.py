"""
data_processor.py
=================
Reads raw sales data from an Excel file, aggregates it by (State, Date),
resamples each state's time-series to a weekly (W-MON) frequency, and
fills any gaps via linear interpolation + forward/backward fill.

Expected Excel columns
----------------------
  State    – geographic region identifier  (str)
  Date     – transaction date              (parseable as datetime)
  Total    – sale amount                   (numeric)
  Category – product category              (str, used only for filtering)

Public API
----------
  load_and_process(filepath, category=None)
      → dict[str, pd.Series]   {state_name: weekly_sales_series}
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
REQUIRED_COLUMNS = {"State", "Date", "Total", "Category"}
RESAMPLE_FREQ = "W-MON"  # ISO week starting Monday


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _validate_columns(df: pd.DataFrame) -> None:
    """Raise ValueError if any required column is missing."""
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Excel file is missing required columns: {sorted(missing)}. "
            f"Found: {sorted(df.columns)}"
        )


def _read_excel(filepath: str | Path) -> pd.DataFrame:
    """Read the Excel workbook and do minimal type coercion."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    logger.info("Reading Excel file: %s", filepath)
    df = pd.read_excel(filepath, engine="openpyxl")

    _validate_columns(df)

    # --- parse Date column --------------------------------------------------
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    bad_dates = df["Date"].isna().sum()
    if bad_dates:
        logger.warning(
            "%d rows have unparseable dates and will be dropped.", bad_dates
        )
        df = df.dropna(subset=["Date"])

    # --- coerce Total to numeric --------------------------------------------
    df["Total"] = pd.to_numeric(df["Total"], errors="coerce").fillna(0.0)

    # --- clean State column -------------------------------------------------
    df["State"] = df["State"].astype(str).str.strip()

    logger.info(
        "Loaded %d rows spanning %s → %s",
        len(df),
        df["Date"].min().date(),
        df["Date"].max().date(),
    )
    return df


def _aggregate_by_state_date(df: pd.DataFrame) -> pd.DataFrame:
    """Group by (State, Date), summing Total across all transactions."""
    agg = (
        df.groupby(["State", "Date"], as_index=False)["Total"]
        .sum()
        .sort_values(["State", "Date"])
        .reset_index(drop=True)
    )
    logger.info(
        "Aggregated to %d (State, Date) records across %d states.",
        len(agg),
        agg["State"].nunique(),
    )
    return agg


def _resample_and_fill(series: pd.Series) -> pd.Series:
    """
    Resample a single state's daily-level series to weekly (W-MON),
    then fill gaps:
      1. Linear interpolation for interior NaNs
      2. Forward-fill for trailing edge NaNs
      3. Backward-fill for leading edge NaNs
    """
    # Resample to weekly, summing sales within each week
    weekly = series.resample(RESAMPLE_FREQ).sum()

    # Replace exact zeros that came from missing weeks with NaN
    # so interpolation treats them as gaps (only if the original
    # daily data had no entry for that entire week).
    # We identify "true zeros" vs "gap zeros" by checking if the
    # original series had *any* data points in each week.
    counts = series.resample(RESAMPLE_FREQ).count()
    weekly[counts == 0] = np.nan

    # Step 1 – linear interpolation for interior gaps
    weekly = weekly.interpolate(method="linear")

    # Step 2 – forward-fill trailing edge
    weekly = weekly.ffill()

    # Step 3 – backward-fill leading edge
    weekly = weekly.bfill()

    weekly.name = "Weekly_Sales"
    return weekly


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def load_and_process(
    filepath: str | Path,
    category: Optional[str] = None,
) -> Dict[str, pd.Series]:
    """
    End-to-end pipeline: read → (optionally filter by category) →
    aggregate → resample → fill gaps.

    Parameters
    ----------
    filepath : str | Path
        Path to the Excel workbook (e.g. ``data/sales_data.xlsx``).
    category : str, optional
        If provided, only rows matching this Category value are kept.

    Returns
    -------
    dict[str, pd.Series]
        Mapping from state name to a ``pd.Series`` with a
        ``DatetimeIndex`` at weekly (W-MON) frequency.
    """
    df = _read_excel(filepath)

    # Optional category filter
    if category is not None:
        df = df[df["Category"].str.strip().str.lower() == category.strip().lower()]
        if df.empty:
            raise ValueError(f"No data found for category '{category}'.")
        logger.info("Filtered to category '%s': %d rows.", category, len(df))

    # Aggregate
    agg = _aggregate_by_state_date(df)

    # Build per-state weekly series
    state_series: Dict[str, pd.Series] = {}

    for state, group in agg.groupby("State"):
        ts = group.set_index("Date")["Total"].sort_index()

        # Ensure we don't have duplicate dates within a state
        ts = ts.groupby(ts.index).sum()

        weekly = _resample_and_fill(ts)
        state_series[state] = weekly

        logger.info(
            "  %-20s  %d weekly points  [%s → %s]",
            state,
            len(weekly),
            weekly.index.min().date(),
            weekly.index.max().date(),
        )

    logger.info(
        "Processing complete: %d states, %d total weekly observations.",
        len(state_series),
        sum(len(s) for s in state_series.values()),
    )
    return state_series


def build_dataset(
    filepath: str | Path = "data/sales_data.xlsx",
    category: Optional[str] = None,
) -> Dict[str, pd.Series]:
    """Convenience alias for :func:`load_and_process`."""
    return load_and_process(filepath, category=category)


# ---------------------------------------------------------------------------
# Quick CLI sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
    )

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sales_data.xlsx"
    result = load_and_process(path)

    print(f"\n{'='*60}")
    print(f"States processed: {len(result)}")
    for name, series in result.items():
        print(f"\n▸ {name}  ({len(series)} weeks)")
        print(series.head(10).to_string())
    print(f"\n{'='*60}")
