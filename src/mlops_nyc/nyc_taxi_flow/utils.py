import json
import os
from pathlib import Path

import duckdb
import mlflow
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

# =====================================================================
# SHARED FEATURE CONSTANTS
# =====================================================================
LAGS = [1, 2, 4, 8, 96, 672]
ROLLS = {"roll_mean_1h": 4, "roll_mean_2h": 8, "roll_mean_5h": 20}
WEATHER_FEATS = {"temp", "prcp", "wspd", "pres"}
PROPHET_FEATS = ["prophet_yhat", "prophet_daily", "prophet_weekly", "prophet_yearly"]

FOURIER_NAMES = [
    f"{prefix}_{fn}{k}"
    for prefix, _ in [("day", 96), ("week", 672)]
    for k in (1, 2, 3)
    for fn in ("sin", "cos")
]

BASE_FEATS = (
    [
        "PULocationID",
        "month",
        "hour",
        "dow",
        "is_weekend",
        "is_holiday",
        "is_xmas_eve",
        "is_newyear_eve",
        "temp",
        "prcp",
        "wspd",
        "pres",
    ]
    + [f"lag_{k}" for k in LAGS]
    + list(ROLLS.keys())
    + FOURIER_NAMES
)
NO_WEATHER_FEATS = [f for f in BASE_FEATS if f not in WEATHER_FEATS]

FEAT_MAP = {
    "base": BASE_FEATS,
    "no_weather": NO_WEATHER_FEATS,
    "no_weather_prophet": NO_WEATHER_FEATS + PROPHET_FEATS,
}

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


# =====================================================================
# CONFIG, PATHS & MODEL SPEC (SINGLE-JSON TUNED PARAMS)
# =====================================================================
def load_config(path: str | Path | None = None, dev: bool = False) -> dict:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute() and not cfg_path.exists():
        cfg_path = Path(__file__).resolve().parent / cfg_path
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if dev:
        cfg["pipeline"].update(cfg["dev_override"])
    cfg["dev"] = bool(dev)
    return cfg


def get_paths(cfg: dict | None = None) -> dict[str, Path]:
    if cfg is None:
        cfg = load_config()

    repo_root = Path(__file__).resolve().parents[3]
    env_root = os.getenv("PROJECT_DIR")
    root_val = env_root or cfg.get("paths", {}).get("project_root")

    if not root_val or str(root_val).strip() == ".":
        project_root = repo_root
    else:
        p = Path(root_val)
        project_root = p.resolve() if p.is_absolute() else (repo_root / p).resolve()

    data_dir = project_root / "data"
    artifacts_dir = project_root / "artifacts"

    paths = {
        "PROJECT": project_root,
        "DATA": data_dir,
        "RAW": data_dir / "raw" / "nyc",
        "EXT": data_dir / "external",
        "DEM": data_dir / "processed" / "demand_15m",
        "ZON": data_dir / "processed" / "demand_15m_zoned",
        "HOL": data_dir / "features" / "demand_15m_holiday",
        "ENR": data_dir / "features" / "demand_15m_enriched",
        "FE": data_dir / "features" / "fe_all",
        "PFE": data_dir / "features" / "fe_prophet",
        "TMP": data_dir / ".ducktmp",
        "ARTIFACTS": artifacts_dir,
        "MODELS": artifacts_dir / "models",
        "TUNED": artifacts_dir / "models" / "tuned",
        "PLOTS": artifacts_dir / "plots",
        "EVAL": artifacts_dir / "evaluation",
        "REPORTS": artifacts_dir / "reports",
    }

    # Ensure output/working directories exist (leave RAW untouched so missing data fails loudly)
    for key, p in paths.items():
        if key != "RAW":
            p.mkdir(parents=True, exist_ok=True)

    return paths


def save_model_spec(
    models_dir: Path,
    candidate: str,
    flavor: str,
    features: str,
    params: dict,
    optuna_raw_params: dict | None = None,
    tune_year: int | None = None,
    best_valid_wape: float | None = None,
) -> Path:
    tuned_dir = models_dir / "tuned"
    tuned_dir.mkdir(parents=True, exist_ok=True)
    spec = {
        "candidate": candidate,
        "flavor": flavor,
        "features": features,
        "tune_year": tune_year,
        "best_valid_wape": float(best_valid_wape) if best_valid_wape is not None else None,
        "params": dict(params),
        "optuna_raw_params": dict(optuna_raw_params) if optuna_raw_params is not None else None,
    }
    out_path = tuned_dir / f"{candidate}.json"
    out_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"Saved tuned model spec to {out_path}")
    return out_path


def load_model_spec(
    name: str, cfg: dict, models_dir: Path, use_tuned: bool = True
) -> dict:
    # Handle legacy CV names like 'xgb_tweedie_tuned' cleanly
    base_name = name.removesuffix("_tuned") if (name not in cfg["candidates"] and name.endswith("_tuned")) else name

    # 1. New single-JSON tuned spec: artifacts/models/tuned/<candidate>.json
    tuned_file = models_dir / "tuned" / f"{base_name}.json"
    if use_tuned and tuned_file.exists():
        spec = json.loads(tuned_file.read_text(encoding="utf-8"))
        spec["source"] = str(tuned_file)
        print(f"Loaded tuned spec for '{base_name}' ({spec['flavor']}) from {tuned_file}")
        return spec

    # 2. Backwards compatibility for legacy artifacts/models/<name>_params.json
    if use_tuned and base_name in cfg["candidates"]:
        for legacy_file in (models_dir / f"{name}_params.json", models_dir / f"{base_name}_tuned_params.json"):
            if legacy_file.exists():
                base = cfg["candidates"][base_name]
                params = json.loads(legacy_file.read_text(encoding="utf-8"))
                print(f"Loaded legacy tuned params for '{base_name}' from {legacy_file}")
                return {
                    "candidate": base_name,
                    "flavor": base["flavor"],
                    "features": base.get("features", "base"),
                    "params": params,
                    "source": str(legacy_file),
                }

    if base_name not in cfg["candidates"]:
        raise ValueError(
            f"Unknown candidate '{name}'. Available: {list(cfg['candidates'].keys())}"
        )
    base = cfg["candidates"][base_name]
    return {
        "candidate": base_name,
        "flavor": base["flavor"],
        "features": base.get("features", "base"),
        "params": dict(base["params"]),
        "source": "config.yaml",
    }


# =====================================================================
# SETUP MLFLOW
# =====================================================================
def setup_mlflow(cfg: dict) -> str:
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(dotenv_path=env_path if env_path.exists() else None)
    m_cfg = cfg["mlflow"]
    uri = os.getenv("MLFLOW_TRACKING_URI", m_cfg["tracking_uri"])
    exp_name = os.getenv("MLFLOW_EXPERIMENT_NAME", m_cfg["experiment_name"])
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(exp_name)
    return m_cfg["registered_model_name"]


# =====================================================================
# DUCKDB, DATA & METRIC HELPERS
# =====================================================================
def connect_duckdb(tmp_dir: Path, memory_limit: str = "6GB", threads: int = 6):
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    con.execute(f"SET temp_directory='{tmp_dir.as_posix()}'")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={threads}")
    return con


def sql_list(paths) -> str:
    return (
        "["
        + ",".join("'" + Path(p).as_posix().replace("'", "''") + "'" for p in paths)
        + "]"
    )


def part(root: Path, y: int, m: int) -> Path:
    return root / f"{y}" / f"{y}-{m:02d}.parquet"


def copy_to(con, query: str, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({query}) TO '{path.as_posix()}' (FORMAT PARQUET)")


def get_available_months(fe_dir: Path):
    months = []
    for f in sorted(fe_dir.glob("*/*.parquet")):
        y_str, m_str = f.stem.split("-")
        months.append((int(y_str), int(m_str)))
    assert months, f"No feature files found in {fe_dir}. Run features.py first."
    return sorted(months)


def month_ranges(months, year: int):
    for y, m in months:
        if y == year:
            s = pd.Timestamp(y, m, 1)
            yield s, s + pd.offsets.MonthBegin(1)


def load_data(
    con, fe_files, pfe_dir: Path, start, end, feats, cap=None, fold=None, seed: int = 42
):
    where = f"ts_15m >= TIMESTAMP '{start}' AND ts_15m < TIMESTAMP '{end}'"
    src = f"read_parquet({sql_list(fe_files)})"
    if cap:
        n = con.execute(f"SELECT COUNT(*) FROM {src} WHERE {where}").fetchone()[0]
        if n > cap:
            where += f" AND hash(PULocationID, ts_15m, {seed}) % 1000000 < {int(cap / n * 1e6)}"
    if any(f in PROPHET_FEATS for f in feats):
        assert fold is not None, "fold (test year) is required when loading Prophet features."
        pf = pfe_dir / f"test_{fold}" / "part.parquet"
        assert pf.exists(), f"Prophet features not found: {pf}. Run features.py first."
        src += f" LEFT JOIN read_parquet('{pf.as_posix()}') AS p USING (ts_15m)"
    cols = ", ".join(f"{c}::FLOAT AS {c}" for c in feats)
    res = con.execute(
        f"SELECT {cols}, pickups::FLOAT AS target FROM {src} WHERE {where}"
    ).fetchnumpy()
    y = np.asarray(res.pop("target"), dtype=np.float32)
    X = np.empty((len(y), len(feats)), dtype=np.float32)
    for i, c in enumerate(feats):
        X[:, i] = np.ma.filled(res.pop(c), np.nan)
    return X, y


def metrics(y, p) -> dict[str, float]:
    y, p = y.astype("float64"), np.clip(p, 0, None).astype("float64")
    err, nz = y - p, y > 0
    return {
        "wape": float(np.abs(err).sum() / y.sum() * 100),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - np.sum(err**2) / np.sum((y - y.mean()) ** 2)),
        "mape_nonzero": float(np.mean(np.abs(err[nz]) / y[nz]) * 100),
    }


def to_catboost_df(X: np.ndarray, feats) -> pd.DataFrame:
    df = pd.DataFrame(X, columns=list(feats))
    if "PULocationID" in df.columns:
        df["PULocationID"] = df["PULocationID"].fillna(-1).astype(np.int32)
    return df


def predict(flavor: str, bst, feats, X):
    if flavor == "lgb":
        p = bst.predict(X)
    elif flavor == "cat":
        from catboost import Pool

        cat_cols = ["PULocationID"] if "PULocationID" in feats else []
        p = bst.predict(Pool(to_catboost_df(X, feats), cat_features=cat_cols))
    else:
        import xgboost as xgb

        kw = dict(
            feature_names=list(feats),
            enable_categorical=True,
            feature_types=["c" if f == "PULocationID" else "float" for f in feats],
        )
        p = bst.predict(xgb.DMatrix(X, **kw))
    return np.clip(p, 0, None)
