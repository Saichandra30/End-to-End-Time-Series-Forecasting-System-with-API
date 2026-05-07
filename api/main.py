"""
api/main.py
===========
FastAPI application for the sales forecasting system.

Endpoints
---------
  GET  /                        Health check
  GET  /states                  List available states
  POST /forecast/{state}        Run forecast for a single state
  POST /forecast/batch          Run forecast for multiple states
  GET  /forecast/cached/{state} Retrieve a previously cached forecast

Start with:
    uvicorn api.main:app --reload
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Ensure project root is importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processor import build_dataset  # noqa: E402
from src.forecaster import StateForecastPipeline  # noqa: E402

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("api")

# ---------------------------------------------------------------------------
# App & global state
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Sales Forecasting API",
    description="Multi-model weekly sales forecasting system (ARIMA, Prophet, XGBoost, LSTM).",
    version="1.0.0",
)

DATA_PATH = PROJECT_ROOT / "data" / "sales_data.xlsx"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# In-memory dataset cache (loaded once on first request)
_dataset: Optional[Dict] = None
# In-memory forecast result cache
_forecast_cache: Dict[str, dict] = {}


def _get_dataset() -> Dict:
    """Lazy-load the dataset on first access."""
    global _dataset
    if _dataset is None:
        if not DATA_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Dataset not found at {DATA_PATH}. Place sales_data.xlsx in the data/ folder.",
            )
        logger.info("Loading dataset from %s ...", DATA_PATH)
        _dataset = build_dataset(str(DATA_PATH))
        logger.info("Dataset loaded: %d states.", len(_dataset))
    return _dataset


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str = "healthy"
    service: str = "Sales Forecasting API"
    version: str = "1.0.0"
    dataset_loaded: bool = False
    states_available: int = 0


class StateListResponse(BaseModel):
    count: int
    states: List[str]


class ForecastMetrics(BaseModel):
    rmse: float
    mae: float
    mape: float


class ForecastResponse(BaseModel):
    state: str
    best_model: str
    metrics: ForecastMetrics
    all_metrics: Dict[str, ForecastMetrics] = {}
    forecast_dates: List[str]
    forecast_values: List[float]
    forecast: List[Dict[str, object]] = []
    elapsed_seconds: float = 0.0


class BatchRequest(BaseModel):
    states: List[str] = Field(..., min_length=1, description="List of state names to forecast")
    horizon_weeks: int = Field(default=8, ge=1, le=52, description="Forecast horizon in weeks")
    skip_lstm: bool = Field(default=False, description="Skip LSTM model evaluation")


class BatchResponse(BaseModel):
    total_states: int
    successful: int
    failed: int
    results: List[ForecastResponse]
    errors: Dict[str, str]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/", response_model=HealthResponse, tags=["System"])
def health_check():
    """Health check endpoint."""
    ds = _dataset
    return HealthResponse(
        dataset_loaded=ds is not None,
        states_available=len(ds) if ds else 0,
    )


@app.get("/states", response_model=StateListResponse, tags=["Data"])
def list_states():
    """List all available states in the dataset."""
    ds = _get_dataset()
    states = sorted(ds.keys())
    return StateListResponse(count=len(states), states=states)


# --- Static-path routes FIRST (before the {state} catch-all) ---------------

@app.post("/forecast/batch", response_model=BatchResponse, tags=["Forecasting"])
def forecast_batch(request: BatchRequest):
    """Run forecasts for multiple states in one request."""
    ds = _get_dataset()
    results: List[ForecastResponse] = []
    errors: Dict[str, str] = {}

    for state in request.states:
        try:
            if state not in ds:
                errors[state] = f"State '{state}' not found in dataset."
                continue

            series = ds[state]
            t0 = time.time()
            pipeline = StateForecastPipeline(
                state=state,
                series=series,
                val_weeks=min(8, len(series) // 3),
                skip_lstm=request.skip_lstm,
            )
            result = pipeline.run(horizon=request.horizon_weeks)
            elapsed = round(time.time() - t0, 2)

            response_data = {
                "state": result.state,
                "best_model": result.best_model,
                "metrics": result.metrics,
                "forecast_dates": result.forecast_dates,
                "forecast_values": result.forecast_values,
                "elapsed_seconds": elapsed,
            }

            _forecast_cache[state] = response_data

            safe_name = state.replace(" ", "_").lower()
            out_path = ARTIFACTS_DIR / f"{safe_name}_forecast.json"
            out_path.write_text(json.dumps(response_data, indent=2), encoding="utf-8")

            results.append(ForecastResponse(**response_data))

        except Exception as exc:
            logger.error("Failed to forecast %s: %s", state, exc, exc_info=True)
            errors[state] = str(exc)

    return BatchResponse(
        total_states=len(request.states),
        successful=len(results),
        failed=len(errors),
        results=results,
        errors=errors,
    )


@app.get("/forecast/cached/{state}", response_model=ForecastResponse, tags=["Forecasting"])
def get_cached_forecast(state: str):
    """Retrieve a previously cached forecast result."""
    # Check in-memory cache first
    if state in _forecast_cache:
        return ForecastResponse(**_forecast_cache[state])

    # Fall back to disk
    safe_name = state.replace(" ", "_").lower()
    json_path = ARTIFACTS_DIR / f"{safe_name}_forecast.json"

    if json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        _forecast_cache[state] = data
        return ForecastResponse(**data)

    raise HTTPException(
        status_code=404,
        detail=f"No cached forecast for '{state}'. Run POST /forecast/{state} first.",
    )


# --- Catch-all {state} route LAST ------------------------------------------

@app.post("/forecast/{state}", response_model=ForecastResponse, tags=["Forecasting"])
def forecast_state(
    state: str,
    horizon: int = Query(default=8, ge=1, le=52, description="Forecast horizon in weeks"),
    skip_lstm: bool = Query(default=False, description="Skip LSTM model"),
):
    """Run the full forecasting pipeline for a single state."""
    ds = _get_dataset()

    if state not in ds:
        raise HTTPException(
            status_code=404,
            detail=f"State '{state}' not found. Use /states to see available options.",
        )

    series = ds[state]
    logger.info("Forecasting %s (horizon=%d, skip_lstm=%s) ...", state, horizon, skip_lstm)

    t0 = time.time()
    pipeline = StateForecastPipeline(
        state=state,
        series=series,
        val_weeks=min(8, len(series) // 3),
        skip_lstm=skip_lstm,
    )
    result = pipeline.run(horizon=horizon)
    elapsed = round(time.time() - t0, 2)

    response_data = {
        "state": result.state,
        "best_model": result.best_model,
        "metrics": result.metrics,
        "all_metrics": result.all_metrics,
        "forecast_dates": result.forecast_dates,
        "forecast_values": result.forecast_values,
        "forecast": [
            {"date": d, "predicted_sales": v}
            for d, v in zip(result.forecast_dates, result.forecast_values)
        ],
        "elapsed_seconds": elapsed,
    }

    # Cache the result
    _forecast_cache[state] = response_data

    # Also save to disk
    safe_name = state.replace(" ", "_").lower()
    out_path = ARTIFACTS_DIR / f"{safe_name}_forecast.json"
    out_path.write_text(json.dumps(response_data, indent=2), encoding="utf-8")
    logger.info("Saved forecast to %s", out_path)

    return ForecastResponse(**response_data)
