# NYC Taxi Data Crawler (`dataset_fetch.py`)

Downloads NYC TLC Yellow & Green Taxi trip `.parquet` files backwards from a starting month until a target size (`--target-gb`) is reached, with `HEAD` size pre-checks, rate-limit cooldowns, and `manifest.csv` logging.

## Quick Usage

### 1. Dry-run (check available files & sizes without downloading)
```powershell
uv run python src/mlops_nyc/data_crawler/dataset_fetch.py --start 2025-07 --sources yellow green --target-gb 0.2 --dry-run
```

### 2. Download a small sample (~200 MB) for local development
```powershell
uv run python src/mlops_nyc/data_crawler/dataset_fetch.py --start 2025-07 --sources yellow green --target-gb 0.2 --out data/nyc
```

### 3. Download a larger dataset (e.g., 10 GB)
```powershell
uv run python src/mlops_nyc/data_crawler/dataset_fetch.py --start 2025-07 --sources yellow green --target-gb 10 --out data/nyc
```

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--sources` | `yellow green` | Dataset sources to fetch (`yellow`, `green`) |
| `--target-gb` | `10.0` | Stop once downloaded bytes reach this size (GB) |
| `--out` | `data/nyc` | Output directory |
| `--start` | Current UTC month | Starting month in `YYYY-MM` format (crawls backwards to `2010`) |
| `--dry-run` | `false` | Probe file sizes via `HEAD` and write `manifest.csv` without downloading |
| `--cooldown-min` | `3` | Cooldown duration (minutes) on HTTP `403`/`429`/`5xx` rate-limits |
| `--timeout` | `60` | HTTP timeout (seconds) for `GET` requests |

## Output Structure

```text
data/nyc/
├── manifest.csv
├── yellow/
│   └── 2025/
│       └── yellow_tripdata_2025-07.parquet
└── green/
    └── 2025/
        └── green_tripdata_2025-07.parquet
```

## Programmatic Usage

```python
from mlops_nyc.data_crawler.dataset_fetch import download_data

ok = download_data(
    data_dir="data/nyc",
    start_month="2025-07",
    target_gb=0.2,
    sources=["yellow", "green"],
)
```
