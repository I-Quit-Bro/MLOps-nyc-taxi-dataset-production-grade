# MLOps_NYC — End-to-End NYC Taxi Demand Forecasting

A production-grade MLOps system for **15-minute NYC Taxi demand forecasting** across Yellow and Green taxi zones. It covers automated data ingestion, DuckDB-powered feature engineering, GPU-accelerated multi-model training (LightGBM, XGBoost, CatBoost) with Optuna tuning, MLflow model registry with PostgreSQL + MinIO, Prefect 3 orchestration with drift-triggered auto-retraining, FastAPI serving, and Prometheus + Grafana observability.

![MLOps_NYC Architecture](docs/architecture.png)

---

## One-Line Setup (Docker Compose)

Start the entire MLOps stack (PostgreSQL, MinIO, MLflow, Prefect 3, FastAPI, Prometheus, and Grafana) in one command:

```bash
docker compose up -d --build
```

Run the on-demand training, promotion, and monitoring pipeline (GPU-enabled `train` profile):

```bash
docker compose --profile train run --rm trainer python pipeline.py --year 2025
```

> **Note:** On Windows with OneDrive-synced folders or without an NVIDIA GPU, Docker Compose will still build and run all core services; if your host lacks an NVIDIA Container Toolkit runtime, remove or comment out the `deploy.resources.reservations.devices` block in `docker-compose.yml` before running the `trainer` profile.

---

## Service URLs & Ports

| Service | URL | Purpose | Credentials / Notes |
| :--- | :--- | :--- | :--- |
| **FastAPI & Web UI** | http://localhost:8000 | Interactive forecast UI + REST API | Swagger docs at `/docs` |
| **MLflow** | http://localhost:5000 | Experiment tracking & Model Registry | Backend: Postgres, Artifacts: MinIO S3 |
| **Prefect 3 UI** | http://localhost:4200 | Workflow orchestration & schedules | `nyc_taxi_flow`, `monitor_flow` |
| **Grafana** | http://localhost:3000 | Provisioned MLOps & API dashboards | `admin` / `admin` |
| **Prometheus** | http://localhost:9090 | Metrics scraping & alert rules | Scrapes `fastapi:8000/metrics` every 15s |
| **MinIO Console** | http://localhost:9001 | S3-compatible artifact storage UI | `minioadmin` / `minioadmin` (S3 API on `:9000`) |
| **PostgreSQL 16** | `localhost:5432` | MLflow metadata backend store | `mlflow` / `mlflow` (DB: `mlflow`) |

---

## Architecture Overview

1. **Data Ingestion (`src/mlops_nyc/data_crawler/dataset_fetch.py`)**
   - Crawls NYC TLC Yellow & Green trip `.parquet` files backwards from a target month up to a configurable size (`--target-gb`), with `HEAD` pre-checks, rate-limit cooldowns, and `manifest.csv` lineage logging.
2. **Feature Engineering (`src/mlops_nyc/nyc_taxi_flow/features.py`)**
   - Aggregates raw trip records into 15-minute pickup demand per taxi zone using **DuckDB**, enriched with US holidays (`holidays`), hourly weather (`meteostat`), Prophet seasonality components (`prophet`), and lag/rolling features.
3. **Training & Tuning (`src/mlops_nyc/nyc_taxi_flow/train.py`, `promote.py`)**
   - Trains **LightGBM**, **XGBoost**, and **CatBoost** candidates (`tweedie` and `poisson` objectives) with optional **Optuna** hyperparameter tuning.
   - Logs parameters, holdout WAPE/RMSE, and model artifacts to **MLflow**, and promotes the winning model to the `@champion` alias via `promote.py`.
4. **Orchestration & Auto-Retraining (`src/mlops_nyc/nyc_taxi_flow/pipeline.py`)**
   - **Prefect 3** flows (`nyc_taxi_flow`, `monitor_flow`, and scheduled `--mode serve-monitor`) run validation, drift checks, and automatically trigger retraining when WAPE degrades or drift exceeds thresholds (guarded by a 24-hour cooldown).
5. **Serving (`src/mlops_nyc/serving/api.py`, `service.py`)**
   - **FastAPI** loads the `@champion` model from MLflow/MinIO (with local artifact fallback), serves a static web dashboard at `/`, and exposes JSON forecast endpoints + `/metrics`.
6. **Monitoring & Alerting (`src/mlops_nyc/nyc_taxi_flow/monitor.py`, `src/mlops_nyc/monitoring/`)**
   - Evaluates model health against a naive 15-minute baseline and runs **Evidently** year-over-year (YoY) data drift detection.
   - **Prometheus** scrapes `/metrics` and evaluates `alert_rules.yml`; **Grafana** visualizes system, model, and drift metrics via provisioned dashboards.

---

## Project Structure

```text
MLOps_NYC/
├── docker-compose.yml                  # Full multi-container stack + train profile
├── Dockerfile.mlflow                   # MLflow v3.19.0 + psycopg + boto3
├── Dockerfile.serving                  # Lightweight FastAPI serving image
├── Dockerfile.train                    # Training, monitoring & Prefect worker image
├── pyproject.toml                      # Project metadata, dependencies & pytest config
├── uv.lock                             # Reproducible uv lockfile
├── docs/
│   └── architecture.png                # System architecture diagram
├── notebooks/
│   └── nyc-taxi-train-mlp.ipynb        # Exploratory training notebook
├── src/mlops_nyc/
│   ├── data_crawler/
│   │   ├── dataset_fetch.py            # NYC TLC Parquet crawler & programmatic wrapper
│   │   └── requirements.txt
│   ├── nyc_taxi_flow/
│   │   ├── config.yaml                 # Pipeline, MLflow, monitor & model candidate config
│   │   ├── features.py                 # DuckDB 15m aggregations, weather, holidays, Prophet FE
│   │   ├── train.py                    # Multi-model training + Optuna tuning
│   │   ├── promote.py                  # Champion model promotion in MLflow Registry
│   │   ├── monitor.py                  # Holdout WAPE evaluation & Evidently YoY drift detection
│   │   ├── pipeline.py                 # Prefect 3 flows (full pipeline, monitor, cron server)
│   │   ├── utils.py                    # Shared paths, config loader & DuckDB helpers
│   │   ├── Makefile                    # Shortcut targets (dev, tune, train, promote, monitor, flow)
│   │   └── requirements.txt
│   ├── serving/
│   │   ├── api.py                      # FastAPI app, Prometheus gauges & endpoints
│   │   ├── service.py                  # ForecastService (MLflow champion loading & inference)
│   │   ├── static/index.html           # Interactive forecast web UI
│   │   └── requirements.txt
│   └── monitoring/
│       ├── prometheus.yml              # Prometheus scrape config
│       ├── alert_rules.yml             # Drift, WAPE degradation & latency alerts
│       └── grafana/provisioning/       # Auto-provisioned Prometheus datasource & dashboards
└── tests/
    ├── test_api.py                     # FastAPI endpoint tests
    ├── test_monitor_drift.py           # Evidently drift & monitor tests
    └── test_pipeline_cli.py            # CLI & pipeline tests
```

---

## Local Development Setup (`uv`)

### 1. Install dependencies
Requires **Python 3.12** (`>=3.12,<3.13`) and [`uv`](https://docs.astral.sh/uv/):

```powershell
uv sync --all-groups --link-mode=copy
```
*(Use `--link-mode=copy` on Windows if the project is inside a OneDrive-synced folder.)*

### 2. Download sample NYC Taxi data
Fetch a ~200 MB sample (latest 2–3 months of Yellow & Green trips) into `data/nyc`:

```powershell
uv run python src/mlops_nyc/data_crawler/dataset_fetch.py --start 2025-07 --sources yellow green --target-gb 0.2 --out data/nyc
```

### 3. Run the ML pipeline locally
From `src/mlops_nyc/nyc_taxi_flow/` (or using the `Makefile` targets):

```bash
# Quick dev run (smaller row caps & rounds)
make dev

# Full training, promotion, and monitoring
make train CAND=xgb_tweedie FEATS=no_weather_prophet
make promote
make monitor YEAR=2025

# Optuna hyperparameter tuning + promote + monitor
make tune-promote TRIALS=15

# Run the full Prefect 3 flow
make flow
```

### 4. Start the FastAPI server locally

```powershell
uv run uvicorn api:app --app-dir src/mlops_nyc/serving --host 127.0.0.1 --port 8000 --reload
```

---

## FastAPI Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive forecast Web UI (`static/index.html`) |
| `GET` | `/health` | Service health & loaded champion model metadata |
| `POST` | `/reload` | Hot-reloads the `@champion` model from MLflow |
| `GET` | `/zones` | Lists available NYC Taxi zone IDs and names |
| `GET` | `/available` | Lists available historical years/months in local data |
| `POST` | `/predict` | Batch demand prediction from JSON `records` |
| `GET` | `/predict/zone` | Historical zone predictions (`zone`, `year`, `month`, `limit`) |
| `GET` | `/predict/future` | Multi-day 15-minute future forecast (`zone`, `start`, `days`, `lookback_weeks`) |
| `GET` | `/sample` | Returns a sample feature record for a given `zone`, `year`, `month` |
| `GET` | `/metrics` | Prometheus metrics endpoint |

---

## Monitoring & Alerting

`api.py` and `prometheus-fastapi-instrumentator` expose HTTP latency/request metrics plus custom MLOps gauges:
- `champion_model_loaded` / `champion_holdout_wape`
- `nyc_taxi_champion_wape_pct` / `nyc_taxi_naive_wape_pct` / `nyc_taxi_model_healthy`
- `nyc_taxi_drift_detected` / `nyc_taxi_drift_share_max` / `nyc_taxi_drift_share_threshold`
- `taxi_predictions_total{endpoint=...}`

Configured alerts in `src/mlops_nyc/monitoring/alert_rules.yml`:
- **`ModelDriftDetected`** (`warning`): `nyc_taxi_drift_detected == 1` for 5m
- **`ModelWapeWorseThanNaive`** (`critical`): `nyc_taxi_model_healthy == 0` for 5m
- **`FastAPIHighLatencyP95`** (`warning`): `/predict` p95 latency > `0.5s` for 5m

---

## Configuration

Key settings live in `src/mlops_nyc/nyc_taxi_flow/config.yaml` and environment variables (`.env` / `docker-compose.yml`):

- **Candidates (`config.yaml`):** `lgbm_tweedie`, `lgbm_poisson`, `xgb_poisson`, `xgb_tweedie` (default), `catboost_tweedie`, `catboost_poisson`
- **Monitor thresholds (`config.yaml`):** `wape_alert_pct: 28.0`, `drift_mode: yoy`, `drift_share_threshold: 0.7`, `retrain_cooldown_hours: 24`
- **Environment variables:** `PROJECT_DIR`, `USE_MLFLOW`, `MLFLOW_TRACKING_URI`, `MLFLOW_MODEL_NAME`, `MLFLOW_MODEL_ALIAS`, `MLFLOW_S3_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `PREFECT_API_URL`

---

## Running Tests

```powershell
uv run pytest
```
