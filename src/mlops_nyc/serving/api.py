from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from service import ForecastService

HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"

service = ForecastService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        meta = service.load_champion()
        print(f"Loaded champion: {meta['run']} ({meta['flavor']})")
    except Exception as exc:
        print(f"[Warning] Champion not loaded on startup: {exc}")
    yield
    service.close()


app = FastAPI(
    title="NYC Taxi Demand Forecast API",
    version="1.1.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return service.health()


@app.post("/reload")
def reload_champion():
    try:
        meta = service.load_champion()
        return {"status": "reloaded", "run": meta.get("run"), "flavor": meta.get("flavor")}
    except Exception as exc:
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
        return service.predict_records(req.records)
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
        return service.predict_zone_history(zone=zone, year=year, month=month, limit=limit)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/predict/future")
def predict_future(
    zone: int = Query(161, ge=1, le=263),
    start: str | None = Query(None, description="ISO start date/time, e.g. 2026-01-01 (defaults to next 15m slot)"),
    days: int = Query(7, ge=1, le=31),
    lookback_weeks: int = Query(8, ge=1, le=12),
):
    try:
        return service.predict_future(
            zone=zone, start=start or None, days=days, lookback_weeks=lookback_weeks
        )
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
