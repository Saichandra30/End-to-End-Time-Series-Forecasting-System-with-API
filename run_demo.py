#!/usr/bin/env python
"""
run_demo.py
===========
End-to-end demonstration of the forecasting pipeline.

Usage
-----
    python run_demo.py --state California --horizon 8 --skip-lstm
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so `src.*` imports resolve
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processor import build_dataset          # noqa: E402
from src.forecaster import StateForecastPipeline       # noqa: E402

# ---------------------------------------------------------------------------
# Synthetic data generator (fallback when sales_data.xlsx is absent)
# ---------------------------------------------------------------------------

def _generate_synthetic_data(filepath: Path) -> None:
    """Create a small synthetic Excel file for demo purposes."""
    rng = np.random.RandomState(42)
    states = ["California", "Texas", "New York"]
    categories = ["Electronics", "Clothing", "Home"]
    rows = []

    for state in states:
        # ~2 years of daily-ish data
        dates = pd.date_range("2022-01-01", "2024-06-30", freq="D")
        for date in dates:
            # skip ~30 % of days randomly to simulate sparse data
            if rng.rand() < 0.3:
                continue
            total = round(rng.uniform(50, 500) + 100 * np.sin(2 * np.pi * date.dayofyear / 365), 2)
            total = max(total, 0)
            rows.append({
                "State": state,
                "Date": date,
                "Total": total,
                "Category": rng.choice(categories),
            })

    df = pd.DataFrame(rows)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(filepath, index=False, engine="openpyxl")
    print(f"  [*] Generated synthetic dataset -> {filepath}  ({len(df):,} rows)")


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

BANNER = """
+==============================================================+
|              SALES  FORECASTING  PIPELINE                    |
|              State: {state:<37s} |
+==============================================================+
"""


def _print_model_table(all_metrics: dict[str, dict[str, float]], best: str) -> None:
    """Print a formatted comparison table of all evaluated models."""
    header = f"  {'Model':<12} {'RMSE':>12} {'MAE':>12} {'MAPE (%)':>12}  "
    sep = "  " + "-" * (len(header) - 2)

    print("\n  -- Model Comparison --")
    print(sep)
    print(header)
    print(sep)

    for name, m in all_metrics.items():
        tag = " <- BEST" if name == best else ""
        rmse = f"{m['rmse']:>12.2f}" if m["rmse"] < float("inf") else f"{'FAILED':>12}"
        mae = f"{m['mae']:>12.2f}" if m["mae"] < float("inf") else f"{'FAILED':>12}"
        mape = f"{m['mape']:>12.2f}" if m["mape"] < float("inf") and not np.isnan(m["mape"]) else f"{'N/A':>12}"
        print(f"  {name:<12} {rmse} {mae} {mape}{tag}")

    print(sep)


def _print_forecast_table(forecast: pd.Series) -> None:
    """Print the forecast as a formatted table."""
    header = f"  {'Week':<6} {'Date':<14} {'Predicted Sales':>18}"
    sep = "  " + "-" * (len(header) - 2)

    print("\n  -- 8-Week Forecast --")
    print(sep)
    print(header)
    print(sep)

    for i, (date, value) in enumerate(forecast.items(), start=1):
        print(f"  {i:<6} {date.strftime('%Y-%m-%d'):<14} ${value:>16,.2f}")

    print(sep)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the sales forecasting demo pipeline."
    )
    parser.add_argument(
        "--state",
        type=str,
        default="California",
        help="State to forecast (default: California)",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=8,
        help="Forecast horizon in weeks (default: 8)",
    )
    parser.add_argument(
        "--skip-lstm",
        action="store_true",
        default=False,
        help="Skip the LSTM model (faster demo run)",
    )
    args = parser.parse_args()

    # --- logging setup -------------------------------------------------------
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    log = logging.getLogger("run_demo")

    # --- banner --------------------------------------------------------------
    print(BANNER.format(state=args.state))

    # --- load data -----------------------------------------------------------
    data_path = PROJECT_ROOT / "data" / "sales_data.xlsx"

    if not data_path.exists():
        print("  [!] sales_data.xlsx not found -- generating synthetic data ...")
        _generate_synthetic_data(data_path)
        print()

    dataset = build_dataset(str(data_path))

    if args.state not in dataset:
        available = ", ".join(sorted(dataset.keys()))
        print(f"\n  [X] State '{args.state}' not found in the dataset.")
        print(f"      Available states: {available}")
        sys.exit(1)

    series = dataset[args.state]

    print(f"  [i] State       : {args.state}")
    print(f"  [i] Observations: {len(series)} weekly data points")
    print(f"  [i] Date range  : {series.index.min().date()} -> {series.index.max().date()}")
    print(f"  [i] Horizon     : {args.horizon} weeks")
    print(f"  [i] Skip LSTM   : {args.skip_lstm}")

    # --- run pipeline --------------------------------------------------------
    print("\n  [..] Running model evaluation ...\n")

    val_weeks = min(8, len(series) // 3)

    pipeline = StateForecastPipeline(
        state=args.state,
        series=series,
        val_weeks=val_weeks,
        skip_lstm=args.skip_lstm,
    )

    result = pipeline.run(horizon=args.horizon)

    # --- collect per-model metrics from the pipeline (no re-evaluation) ------
    all_metrics = result.all_metrics

    # --- display results -----------------------------------------------------
    _print_model_table(all_metrics, best=result.best_model)
    _print_forecast_table(result.forecast)

    # --- save JSON -----------------------------------------------------------
    artifacts_dir = PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    safe_name = args.state.replace(" ", "_").lower()
    out_path = artifacts_dir / f"{safe_name}_forecast.json"
    out_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    print(f"\n  [OK] Results saved -> {out_path}")
    print()


if __name__ == "__main__":
    main()
