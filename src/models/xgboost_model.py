"""
xgboost_model.py
================
XGBRegressor wrapper with recursive (auto-regressive) multi-step forecasting.

Usage
-----
    from src.models.xgboost_model import XGBoostModel

    model = XGBoostModel()
    model.fit(weekly_series)
    forecast = model.predict(steps=8)
    metrics  = model.evaluate(train_series, val_series)
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.feature_engineering import FEATURE_COLS, make_features

logger = logging.getLogger(__name__)


class XGBoostModel:
    """XGBoost regressor with recursive multi-step forecasting."""

    def __init__(self) -> None:
        self.model: Optional[XGBRegressor] = None
        self._train_series: Optional[pd.Series] = None

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(self, series: pd.Series) -> "XGBoostModel":
        """
        Build features from the weekly series and train an XGBRegressor.

        Parameters
        ----------
        series : pd.Series
            Weekly sales with a ``DatetimeIndex`` (W-MON frequency).

        Returns
        -------
        self
        """
        self._train_series = series.copy()

        df = make_features(series)

        X = df[FEATURE_COLS]
        y = df["y"]

        self.model = XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            verbosity=0,
        )
        self.model.fit(X, y)

        logger.info(
            "XGBoost fitted on %d rows × %d features.", len(X), len(FEATURE_COLS)
        )
        return self

    # ------------------------------------------------------------------
    # predict  (recursive / auto-regressive)
    # ------------------------------------------------------------------
    def predict(self, steps: int = 8) -> pd.Series:
        """
        Recursive multi-step forecast.

        At each step the model predicts one week ahead, the prediction
        is appended to the history, features are rebuilt, and the
        process repeats.

        Parameters
        ----------
        steps : int
            Number of weeks to forecast.

        Returns
        -------
        pd.Series
            Forecasted values with a W-MON ``DatetimeIndex``.
        """
        if self.model is None or self._train_series is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        extended = self._train_series.copy()
        predictions = []
        pred_dates = []

        for _ in range(steps):
            # Next Monday after the last date in the series
            next_date = extended.index[-1] + pd.DateOffset(weeks=1)

            # Append a NaN placeholder so make_features can compute
            # lag / rolling features that reference the current position
            placeholder = pd.Series([np.nan], index=[next_date], name=extended.name)
            extended = pd.concat([extended, placeholder])

            # Build features on the extended series (NaN rows get dropped
            # inside make_features, but the last valid row will contain
            # features computed from all prior data)
            feat_df = make_features(extended.dropna())

            if feat_df.empty:
                logger.warning("make_features returned empty — stopping early.")
                break

            # Take the very last row as input
            last_row = feat_df[FEATURE_COLS].iloc[[-1]]
            pred_value = float(self.model.predict(last_row)[0])
            pred_value = max(pred_value, 0.0)  # clip to ≥ 0

            # Replace the NaN placeholder with the real prediction
            extended.iloc[-1] = pred_value

            predictions.append(pred_value)
            pred_dates.append(next_date)

        result = pd.Series(predictions, index=pd.DatetimeIndex(pred_dates), name="forecast")
        result.index.freq = "W-MON"
        return result

    # ------------------------------------------------------------------
    # evaluate
    # ------------------------------------------------------------------
    def evaluate(
        self,
        train_series: pd.Series,
        val_series: pd.Series,
    ) -> Dict[str, float]:
        """
        Fit a temporary model on *train_series* only, forecast
        ``len(val_series)`` steps, and compute error metrics.

        Parameters
        ----------
        train_series : pd.Series
            Training portion (earlier dates).
        val_series : pd.Series
            Validation portion (later dates).

        Returns
        -------
        dict
            Keys: ``rmse``, ``mae``, ``mape``.
        """
        # Fit a fresh, temporary model on train data only
        tmp = XGBoostModel()
        tmp.fit(train_series)

        steps = len(val_series)
        preds = tmp.predict(steps=steps)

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
            "XGBoost evaluate (%d steps): RMSE=%.2f  MAE=%.2f  MAPE=%.2f%%",
            steps,
            rmse,
            mae,
            mape,
        )
        return metrics
