import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import Counter, Gauge
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field
from service import ForecastService

HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"

service = ForecastService()

# Custom Prometheus metrics
MODEL_WAPE = Gauge("nyc_taxi_champion_wape_pct", "Champion holdout WAPE (%)")
NAIVE_WAPE = Gauge("nyc_taxi_naive_wape_pct", "Naive 15m baseline WAPE (%)")
MODEL_HEALTHY = Gauge(
    "nyc_taxi_model_healthy", "1 if champion beats naive baseline, else 0"
)
DRIFT_DETECTED = Gauge(
    "nyc_taxi_drift_detected", "1 if Evidently detected drift, else 0"
)
DRIFT_SHARE_MAX = Gauge(
    "nyc_taxi_drift_share_max", "Max monthly drifted column share (0-1)"
)
DRIFT_THRESHOLD = Gauge(
    "nyc_taxi_drift_share_threshold", "Configured drift share threshold"
)
CHAMPION_LOADED = Gauge(
    "champion_model_loaded", "1 if champion model is loaded, 0 otherwise"
)
CHAMPION_HOLDOUT_WAPE = Gauge(
    "champion_holdout_wape", "Holdout WAPE (%) of the loaded champion"
)
PREDICTIONS_TOTAL = Counter(
    "taxi_predictions_total",
    "Total number of forecast rows/slots returned",
    ["endpoint"],
)

_ARTIFACTS_DIR = Path(os.getenv("PROJECT_DIR", ".")) / "artifacts"


def _sync_champion_gauges():
    if service.meta is not None and service.model is not None:
        CHAMPION_LOADED.set(1)
        wape = service.meta.get("holdout_wape")
        if wape is None:
            wape = service.meta.get("holdout", {}).get("wape")
        if wape is not None:
            CHAMPION_HOLDOUT_WAPE.set(float(wape))
    else:
        CHAMPION_LOADED.set(0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        meta = service.load_champion()
        print(
            f"Loaded champion: {meta['run']} ({meta['flavor']}) from {service.source}"
        )
    except Exception as exc:
        print(f"[Warning] Champion not loaded on startup: {exc}")
    _sync_champion_gauges()
    yield
    service.close()


app = FastAPI(
    title="NYC Taxi Demand Forecast API",
    version="1.2.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Exposes GET /metrics with HTTP request count, status codes, and latency histograms
Instrumentator().instrument(app).expose(app, endpoint="/metrics")


class PredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    _sync_champion_gauges()
    return service.health()


@app.post("/reload")
def reload_champion():
    try:
        meta = service.load_champion()
        _sync_champion_gauges()
        return {
            "status": "reloaded",
            "source": service.source,
            "run": meta.get("run"),
            "flavor": meta.get("flavor"),
        }
    except Exception as exc:
        CHAMPION_LOADED.set(0)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/zones")
def list_zones():
    try:
        return service.list_zones()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/available")
def available_periods():
    try:
        return service.available_periods()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict")
def predict(req: PredictRequest):
    try:
        res = service.predict_records(req.records)
        PREDICTIONS_TOTAL.labels(endpoint="predict").inc(len(res["predictions"]))
        return res
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/predict/zone")
def predict_zone(
    zone: int = Query(161, ge=1, le=263),
    year: int = Query(...),
    month: int = Query(..., ge=1, le=12),
    limit: int = Query(192, ge=16, le=3000),
):
    try:
        res = service.predict_zone_history(
            zone=zone, year=year, month=month, limit=limit
        )
        PREDICTIONS_TOTAL.labels(endpoint="predict_zone").inc(res["n_rows"])
        return res
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/predict/future")
def predict_future(
    zone: int = Query(161, ge=1, le=263),
    start: str | None = Query(
        None,
        description="ISO start date/time, e.g. 2026-01-01 (defaults to next 15m slot)",
    ),
    days: int = Query(7, ge=1, le=31),
    lookback_weeks: int = Query(8, ge=1, le=12),
):
    try:
        res = service.predict_future(
            zone=zone, start=start or None, days=days, lookback_weeks=lookback_weeks
        )
        PREDICTIONS_TOTAL.labels(endpoint="predict_future").inc(res["n_slots"])
        return res
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/sample")
def sample_record(
    zone: int = Query(161, ge=1, le=263),
    year: int = Query(...),
    month: int = Query(..., ge=1, le=12),
):
    try:
        return service.sample_record(zone=zone, year=year, month=month)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
