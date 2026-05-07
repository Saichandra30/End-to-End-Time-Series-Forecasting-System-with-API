"""
models/arima_model.py
---------------------
Fast ARIMA model -- tests 9 proven candidates instead of 108 combinations.
Runs in under 60 seconds (was 15-18 minutes with full grid search).
"""

import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tools.sm_exceptions import ConvergenceWarning
import logging

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# Only 9 candidates -- proven best ARIMA orders for weekly retail data
ARIMA_CANDIDATES = [
    (0, 1, 1), (1, 1, 0), (1, 1, 1),
    (0, 1, 2), (2, 1, 0), (2, 1, 1),
    (1, 1, 2), (2, 1, 2), (0, 2, 1),
]


def _auto_order(series: pd.Series) -> tuple:
    """
    AIC search over 9 proven ARIMA orders.
    No seasonal terms -- SARIMA with m=52 on 5 years of data is impractical.
    Runs in under 60 seconds.
    """
    best_aic   = np.inf
    best_order = (1, 1, 1)

    for order in ARIMA_CANDIDATES:
        try:
            mod = SARIMAX(
                series,
                order=order,
                seasonal_order=(0, 0, 0, 0),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            result = mod.fit(disp=False, maxiter=75)
            if result.aic < best_aic:
                best_aic   = result.aic
                best_order = order
        except Exception:
            continue

    log.info("Best ARIMA order=%s  AIC=%.2f", best_order, best_aic)
    return best_order, (0, 0, 0, 0)


class ARIMAModel:
    """Wrapper around statsmodels SARIMAX with fast auto-order selection."""

    def __init__(self, auto_order=True,
                 order=(1, 1, 1),
                 seasonal_order=(0, 0, 0, 0)):
        self.auto_order     = auto_order
        self.order          = order
        self.seasonal_order = seasonal_order
        self._fitted        = None

    def fit(self, series: pd.Series) -> "ARIMAModel":
        if self.auto_order:
            self.order, self.seasonal_order = _auto_order(series)

        mod = SARIMAX(
            series,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self._fitted = mod.fit(disp=False, maxiter=200)
        log.info("ARIMA fitted: order=%s", self.order)
        return self

    def predict(self, steps: int = 8) -> pd.Series:
        if self._fitted is None:
            raise RuntimeError("Call fit() first.")
        forecast = self._fitted.get_forecast(steps=steps)
        return forecast.predicted_mean.clip(lower=0)

    def evaluate(self, val_series: pd.Series) -> dict:
        steps  = len(val_series)
        preds  = self.predict(steps)
        y_true = val_series.values
        y_pred = preds.values[:steps]
        rmse   = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mae    = np.mean(np.abs(y_true - y_pred))
        mape   = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100
        return {"rmse": rmse, "mae": mae, "mape": mape}
