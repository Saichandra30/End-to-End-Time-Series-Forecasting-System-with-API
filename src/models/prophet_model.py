"""
prophet_model.py
================
Meta Prophet wrapper for weekly sales forecasting.

Usage
-----
    from src.models.prophet_model import ProphetModel

    model = ProphetModel()
    model.fit(weekly_series)
    forecast = model.predict(steps=8)
    metrics  = model.evaluate(val_series)
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ProphetModel:
    """Prophet model with yearly + weekly seasonality for weekly sales data."""

    def __init__(self) -> None:
        self.model = None
        self._train_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _to_prophet_df(series: pd.Series) -> pd.DataFrame:
        """Convert a ``pd.Series`` with DatetimeIndex to Prophet's ds/y format."""
        df = pd.DataFrame({"ds": series.index, "y": series.values})
        df["ds"] = pd.to_datetime(df["ds"])
        return df

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(self, series: pd.Series) -> "ProphetModel":
        """
        Fit a Prophet model on the weekly sales series.

        Parameters
        ----------
        series : pd.Series
            Weekly sales with a ``DatetimeIndex``.

        Returns
        -------
        self
        """
        # Import Prophet lazily so the rest of the package doesn't
        # blow up if prophet isn't installed.
        from prophet import Prophet

        self._train_df = self._to_prophet_df(series)

        logger.info(
            "Prophet fit: %d data points [%s → %s].",
            len(self._train_df),
            self._train_df["ds"].min().date(),
            self._train_df["ds"].max().date(),
        )

        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10.0,
        )

        # Suppress all Prophet / cmdstanpy stdout and warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Prophet (via cmdstanpy) prints progress to stdout/stderr
            devnull = open(os.devnull, "w")
            old_stdout, old_stderr = sys.stdout, sys.stderr
            try:
                sys.stdout = devnull
                sys.stderr = devnull
                self.model.fit(self._train_df)
            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr
                devnull.close()

        logger.info("Prophet model fitted successfully.")
        return self

    # ------------------------------------------------------------------
    # predict
    # ------------------------------------------------------------------
    def predict(self, steps: int = 8) -> pd.Series:
        """
        Forecast *steps* weeks into the future.

        Returns
        -------
        pd.Series
            Forecasted values (``yhat``) clipped to ≥ 0, indexed by date.
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        future = self.model.make_future_dataframe(periods=steps, freq="W")
        forecast = self.model.predict(future)

        # Only the last `steps` rows are the actual forecast horizon
        tail = forecast.tail(steps).copy()
        predictions = tail.set_index("ds")["yhat"].clip(lower=0)
        predictions.name = "forecast"

        return predictions

    # ------------------------------------------------------------------
    # evaluate
    # ------------------------------------------------------------------
    def evaluate(self, val_series: pd.Series) -> Dict[str, float]:
        """
        Forecast ``len(val_series)`` steps and compute error metrics
        against actual values.

        Returns
        -------
        dict
            Keys: ``rmse``, ``mae``, ``mape``.
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        steps = len(val_series)
        preds = self.predict(steps=steps)

        # Align by position
        actual = val_series.values.astype(float)
        predicted = preds.values[:steps].astype(float)

        residuals = actual - predicted

        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        mae = float(np.mean(np.abs(residuals)))

        # MAPE — guard against division by zero
        nonzero_mask = actual != 0
        if nonzero_mask.any():
            mape = float(
                np.mean(np.abs(residuals[nonzero_mask] / actual[nonzero_mask])) * 100
            )
        else:
            mape = float("nan")

        metrics = {"rmse": rmse, "mae": mae, "mape": mape}

        logger.info(
            "Prophet evaluate (%d steps): RMSE=%.2f  MAE=%.2f  MAPE=%.2f%%",
            steps,
            rmse,
            mae,
            mape,
        )
        return metrics
