"""
lstm_model.py
=============
LSTM wrapper (TensorFlow / Keras) for weekly sales forecasting with
min-max scaling, sliding-window training, and recursive multi-step
prediction.

Usage
-----
    from src.models.lstm_model import LSTMModel

    model = LSTMModel()
    model.fit(weekly_series)
    forecast = model.predict(steps=8)
    metrics  = model.evaluate(train_series, val_series)
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

# Suppress TensorFlow C++ / Python logs before any TF import
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf  # noqa: E402

tf.get_logger().setLevel("ERROR")

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # noqa: E402
from tensorflow.keras.layers import Dense, Dropout, LSTM  # noqa: E402
from tensorflow.keras.models import Sequential  # noqa: E402
from tensorflow.keras.optimizers import Adam  # noqa: E402

logger = logging.getLogger(__name__)


class LSTMModel:
    """LSTM regressor with min-max scaling and recursive forecasting."""

    LOOKBACK = 12  # sliding-window size in weeks

    def __init__(self) -> None:
        self.model: Optional[Sequential] = None
        self._scale_min: float = 0.0
        self._scale_range: float = 1.0  # max - min
        self._last_window: Optional[np.ndarray] = None  # last LOOKBACK scaled values

    # ------------------------------------------------------------------
    # scaling helpers
    # ------------------------------------------------------------------
    def _fit_scaler(self, values: np.ndarray) -> None:
        self._scale_min = float(values.min())
        self._scale_range = float(values.max() - values.min())
        if self._scale_range == 0:
            self._scale_range = 1.0  # avoid division by zero

    def _scale(self, values: np.ndarray) -> np.ndarray:
        return (values - self._scale_min) / self._scale_range

    def _inverse_scale(self, values: np.ndarray) -> np.ndarray:
        return values * self._scale_range + self._scale_min

    # ------------------------------------------------------------------
    # sliding windows
    # ------------------------------------------------------------------
    @staticmethod
    def _create_windows(
        scaled: np.ndarray, lookback: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build (X, y) pairs from a 1-D scaled array."""
        X, y = [], []
        for i in range(lookback, len(scaled)):
            X.append(scaled[i - lookback : i])
            y.append(scaled[i])
        return np.array(X), np.array(y)

    # ------------------------------------------------------------------
    # build model
    # ------------------------------------------------------------------
    def _build_model(self) -> Sequential:
        model = Sequential(
            [
                LSTM(64, return_sequences=True, input_shape=(self.LOOKBACK, 1)),
                Dropout(0.2),
                LSTM(32),
                Dropout(0.2),
                Dense(32, activation="relu"),
                Dense(1),
            ]
        )
        model.compile(optimizer=Adam(learning_rate=1e-3), loss="mse")
        return model

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(self, series: pd.Series) -> "LSTMModel":
        """
        Scale, create sliding windows, and train the LSTM.

        Parameters
        ----------
        series : pd.Series
            Weekly sales with a ``DatetimeIndex``.

        Returns
        -------
        self
        """
        values = series.values.astype(float)

        # Fit scaler and transform
        self._fit_scaler(values)
        scaled = self._scale(values)

        # Create sliding windows
        X, y = self._create_windows(scaled, self.LOOKBACK)

        if len(X) == 0:
            raise ValueError(
                f"Series too short ({len(values)} points) for LOOKBACK={self.LOOKBACK}."
            )

        # Reshape X → (samples, LOOKBACK, 1)
        X = X.reshape((X.shape[0], self.LOOKBACK, 1))

        # Build and train
        self.model = self._build_model()

        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=15,
                restore_best_weights=True,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=7,
                min_lr=1e-5,
            ),
        ]

        self.model.fit(
            X,
            y,
            epochs=80,
            batch_size=16,
            validation_split=0.15,
            callbacks=callbacks,
            verbose=0,
        )

        # Store last LOOKBACK scaled values for recursive prediction
        self._last_window = scaled[-self.LOOKBACK :]

        logger.info(
            "LSTM fitted: %d training windows, LOOKBACK=%d.", len(X), self.LOOKBACK
        )
        return self

    # ------------------------------------------------------------------
    # predict (recursive)
    # ------------------------------------------------------------------
    def predict(self, steps: int = 8) -> np.ndarray:
        """
        Recursive multi-step forecast.

        Starts from the last LOOKBACK scaled values, predicts one step,
        appends, slides the window, and repeats.

        Parameters
        ----------
        steps : int
            Number of weeks to forecast.

        Returns
        -------
        np.ndarray
            Forecasted values in original scale, clipped to ≥ 0.
        """
        if self.model is None or self._last_window is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        window = self._last_window.copy()
        predictions_scaled: list[float] = []

        for _ in range(steps):
            # Shape: (1, LOOKBACK, 1)
            x_input = window.reshape((1, self.LOOKBACK, 1))
            pred = float(self.model.predict(x_input, verbose=0)[0, 0])

            predictions_scaled.append(pred)

            # Slide window: drop oldest, append prediction
            window = np.append(window[1:], pred)

        # Inverse-transform and clip
        preds = self._inverse_scale(np.array(predictions_scaled))
        preds = np.clip(preds, 0, None)

        return preds

    # ------------------------------------------------------------------
    # evaluate
    # ------------------------------------------------------------------
    def evaluate(
        self,
        train_series: pd.Series,
        val_series: pd.Series,
    ) -> Dict[str, float]:
        """
        Fit a temporary LSTM on *train_series*, forecast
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
        tmp = LSTMModel()
        tmp.fit(train_series)

        steps = len(val_series)
        preds = tmp.predict(steps=steps)

        actual = val_series.values.astype(float)
        predicted = preds[:steps].astype(float)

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
            "LSTM evaluate (%d steps): RMSE=%.2f  MAE=%.2f  MAPE=%.2f%%",
            steps,
            rmse,
            mae,
            mape,
        )
        return metrics
