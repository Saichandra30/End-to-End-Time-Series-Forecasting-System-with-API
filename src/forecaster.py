"""
forecaster.py
=============
Main forecasting pipeline that evaluates ARIMA, Prophet, XGBoost, and
(optionally) LSTM on a per-state weekly sales series, selects the best
model by validation RMSE, re-fits on the full series, and produces a
multi-step forecast.

Usage
-----
    from src.forecaster import StateForecastPipeline

    pipe = StateForecastPipeline(state="California", series=weekly_sales)
    result = pipe.run(horizon=8)
    print(result.to_dict())
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.models.arima_model import ARIMAModel
from src.models.prophet_model import ProphetModel
from src.models.xgboost_model import XGBoostModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ForecastResult dataclass
# ---------------------------------------------------------------------------
@dataclass
class ForecastResult:
    """Container for the output of a single state's forecasting pipeline."""

    state: str
    best_model: str
    metrics: Dict[str, float]
    forecast: pd.Series
    all_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # Derived fields — computed in __post_init__
    forecast_dates: List[str] = field(default_factory=list, init=False)
    forecast_values: List[float] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.forecast_dates = [
            d.strftime("%Y-%m-%d") for d in self.forecast.index
        ]
        self.forecast_values = [
            round(float(v), 2) for v in self.forecast.values
        ]

    def to_dict(self) -> Dict[str, Any]:
        """Return a fully JSON-serialisable dictionary."""
        return {
            "state": self.state,
            "best_model": self.best_model,
            "metrics": {k: round(float(v), 4) for k, v in self.metrics.items()},
            "forecast_dates": self.forecast_dates,
            "forecast_values": self.forecast_values,
        }


# ---------------------------------------------------------------------------
# StateForecastPipeline
# ---------------------------------------------------------------------------
class StateForecastPipeline:
    """
    End-to-end forecast pipeline for a single state.

    Parameters
    ----------
    state : str
        State name (used for logging / result tagging).
    series : pd.Series
        Weekly sales with a ``DatetimeIndex`` (W-MON frequency).
    val_weeks : int
        Number of trailing weeks held out for validation.
    skip_lstm : bool
        If ``True``, the LSTM model is not evaluated (saves time).
    """

    def __init__(
        self,
        state: str,
        series: pd.Series,
        val_weeks: int = 8,
        skip_lstm: bool = False,
    ) -> None:
        self.state = state
        self.series = series
        self.val_weeks = val_weeks
        self.skip_lstm = skip_lstm

        # Temporal split
        self.train = series.iloc[:-val_weeks]
        self.val = series.iloc[-val_weeks:]

        logger.info(
            "[%s] Pipeline init — %d total weeks, train=%d, val=%d.",
            state,
            len(series),
            len(self.train),
            len(self.val),
        )

    # ------------------------------------------------------------------
    # internal: safe model evaluation
    # ------------------------------------------------------------------
    def _safe_eval(
        self,
        name: str,
        fit_and_eval_fn,
    ) -> tuple[Optional[object], Dict[str, float]]:
        """
        Run *fit_and_eval_fn*, returning (model_instance, metrics).
        On failure, log a warning and return (None, {rmse: inf, ...}).
        """
        try:
            model, metrics = fit_and_eval_fn()
            logger.info(
                "[%s] %s  →  RMSE=%.2f  MAE=%.2f  MAPE=%.2f%%",
                self.state,
                name,
                metrics["rmse"],
                metrics["mae"],
                metrics["mape"],
            )
            return model, metrics
        except Exception as exc:
            logger.warning(
                "[%s] %s failed: %s", self.state, name, exc, exc_info=True
            )
            return None, {"rmse": float("inf"), "mae": float("inf"), "mape": float("inf")}

    # ------------------------------------------------------------------
    # individual model runners
    # ------------------------------------------------------------------
    def _run_arima(self) -> tuple[ARIMAModel, Dict[str, float]]:
        model = ARIMAModel()
        model.fit(self.train)
        metrics = model.evaluate(self.val)
        return model, metrics

    def _run_prophet(self) -> tuple[ProphetModel, Dict[str, float]]:
        model = ProphetModel()
        model.fit(self.train)
        metrics = model.evaluate(self.val)
        return model, metrics

    def _run_xgboost(self) -> tuple[XGBoostModel, Dict[str, float]]:
        model = XGBoostModel()
        model.fit(self.train)
        metrics = model.evaluate(self.train, self.val)
        return model, metrics

    def _run_lstm(self):
        from src.models.lstm_model import LSTMModel
        model = LSTMModel()
        model.fit(self.train)
        metrics = model.evaluate(self.train, self.val)
        return model, metrics

    # ------------------------------------------------------------------
    # run
    # ------------------------------------------------------------------
    def run(self, horizon: int = 8) -> ForecastResult:
        """
        Execute the full pipeline:

        1. Evaluate each candidate model on the train/val split.
        2. Select the winner (lowest validation RMSE).
        3. Re-fit the winner on the **full** series.
        4. Forecast *horizon* weeks into the future.

        Returns
        -------
        ForecastResult
        """
        logger.info("[%s] ── Starting model evaluation ──", self.state)

        candidates: Dict[str, tuple[Optional[object], Dict[str, float]]] = {}

        # 1. ARIMA
        logger.info("[%s] Evaluating ARIMA …", self.state)
        candidates["ARIMA"] = self._safe_eval("ARIMA", self._run_arima)

        # 2. Prophet
        logger.info("[%s] Evaluating Prophet …", self.state)
        candidates["Prophet"] = self._safe_eval("Prophet", self._run_prophet)

        # 3. XGBoost
        logger.info("[%s] Evaluating XGBoost …", self.state)
        candidates["XGBoost"] = self._safe_eval("XGBoost", self._run_xgboost)

        # 4. LSTM (optional)
        if not self.skip_lstm:
            logger.info("[%s] Evaluating LSTM …", self.state)
            candidates["LSTM"] = self._safe_eval("LSTM", self._run_lstm)

        # ----------------------------------------------------------
        # 5. Select best model by lowest RMSE
        # ----------------------------------------------------------
        best_name: str = min(candidates, key=lambda k: candidates[k][1]["rmse"])
        best_model_instance, best_metrics = candidates[best_name]

        # Guard: if even the best has RMSE=inf, nothing succeeded
        if best_metrics["rmse"] == float("inf"):
            raise RuntimeError(
                f"[{self.state}] All models failed during evaluation."
            )

        logger.info(
            "[%s] ── Winner: %s  (RMSE=%.2f) ──",
            self.state,
            best_name,
            best_metrics["rmse"],
        )

        # ----------------------------------------------------------
        # 6. Re-fit the winning model on the FULL series
        # ----------------------------------------------------------
        logger.info("[%s] Re-fitting %s on full series …", self.state, best_name)

        if best_name == "ARIMA":
            final_model = ARIMAModel()
            final_model.fit(self.series)
            raw_forecast = final_model.predict(steps=horizon)

        elif best_name == "Prophet":
            final_model = ProphetModel()
            final_model.fit(self.series)
            raw_forecast = final_model.predict(steps=horizon)

        elif best_name == "XGBoost":
            final_model = XGBoostModel()
            final_model.fit(self.series)
            raw_forecast = final_model.predict(steps=horizon)

        elif best_name == "LSTM":
            from src.models.lstm_model import LSTMModel
            final_model = LSTMModel()
            final_model.fit(self.series)
            raw_preds = final_model.predict(steps=horizon)
            # Build a proper DatetimeIndex for the LSTM output (np.ndarray)
            future_idx = pd.date_range(
                start=self.series.index[-1] + pd.DateOffset(weeks=1),
                periods=horizon,
                freq="W-MON",
            )
            raw_forecast = pd.Series(raw_preds, index=future_idx, name="forecast")

        else:
            raise ValueError(f"Unknown model name: {best_name}")

        # ----------------------------------------------------------
        # 7. Build future DatetimeIndex (normalise for all models)
        # ----------------------------------------------------------
        future_index = pd.date_range(
            start=self.series.index[-1] + pd.DateOffset(weeks=1),
            periods=horizon,
            freq="W-MON",
        )

        forecast_series = pd.Series(
            raw_forecast.values[:horizon],
            index=future_index,
            name="forecast",
        )

        logger.info(
            "[%s] Forecast generated: %d weeks [%s → %s].",
            self.state,
            horizon,
            future_index[0].date(),
            future_index[-1].date(),
        )

        # Collect all per-model metrics for the comparison table
        all_metrics = {
            name: cand[1] for name, cand in candidates.items()
        }

        return ForecastResult(
            state=self.state,
            best_model=best_name,
            metrics=best_metrics,
            forecast=forecast_series,
            all_metrics=all_metrics,
        )
