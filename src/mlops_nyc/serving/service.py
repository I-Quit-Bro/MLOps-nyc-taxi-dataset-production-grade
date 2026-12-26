import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Allow importing shared helpers from sibling `nyc_taxi_flow/`
HERE = Path(__file__).resolve().parent
FLOW_DIR = HERE.parent / "nyc_taxi_flow"
if str(FLOW_DIR) not in sys.path:
    sys.path.insert(0, str(FLOW_DIR))

from utils import (
    PROPHET_FEATS,
    connect_duckdb,
    get_available_months,
    get_paths,
    load_config,
    metrics,
    part,
    predict as model_predict,
    sql_list,
)
from utils import predict as model_predict


class ForecastService:
    """Service layer isolating model loading (MLflow Registry or local), backtest, and future forecasting."""

    def __init__(self):
        self.meta: dict[str, Any] | None = None
        self.model: Any = None
        self.source: str = "none"
        self.paths: dict[str, Path] = {}
        self.con = None

    def close(self):
        if self.con is not None:
            self.con.close()
            self.con = None

    def _ensure_con(self):
        if not self.paths:
            cfg = load_config()
            self.paths = get_paths(cfg)
        if self.con is None:
            self.con = connect_duckdb(self.paths["TMP"])

    def _load_from_mlflow(self, cfg: dict) -> tuple[Any, dict[str, Any]]:
        import mlflow

        m_cfg = cfg["mlflow"]
        uri = os.getenv("MLFLOW_TRACKING_URI", m_cfg["tracking_uri"])
        model_name = os.getenv("MLFLOW_MODEL_NAME", m_cfg["registered_model_name"])
        alias = os.getenv("MLFLOW_MODEL_ALIAS", "champion")

        mlflow.set_tracking_uri(uri)
        client = mlflow.MlflowClient()
        mv = client.get_model_version_by_alias(model_name, alias)
        run = client.get_run(mv.run_id)
        model_uri = f"models:/{model_name}@{alias}"

        # Load local companion metadata if present for features list, else read logged model_spec.json
        local_meta = self.paths["MODELS"] / "champion.json"
        if local_meta.exists():
            meta = json.loads(local_meta.read_text(encoding="utf-8"))
        else:
            meta = {}

        flavor = meta.get("flavor") or run.data.tags.get("library") or "xgb"
        if flavor == "lgb":
            model = mlflow.lightgbm.load_model(model_uri)
        elif flavor == "cat":
            model = mlflow.catboost.load_model(model_uri)
        else:
            model = mlflow.xgboost.load_model(model_uri)

        meta.setdefault("run", run.info.run_name)
        meta.setdefault("flavor", flavor)
        meta.setdefault("model_file", model_uri)
        meta.setdefault("holdout_wape", run.data.metrics.get("holdout_wape"))
        self.source = f"mlflow:{model_uri} (v{mv.version})"
        return model, meta

    def _load_from_local(self) -> tuple[Any, dict[str, Any]]:
        meta_path = self.paths["MODELS"] / "champion.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"No champion metadata found at {meta_path}. Run promote.py first."
            )

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model_path = self.paths["MODELS"] / meta["model_file"]
        if not model_path.exists():
            raise FileNotFoundError(f"Champion model file not found: {model_path}")

        flavor = meta["flavor"]
        if flavor == "lgb":
            import lightgbm as lgb

            model = lgb.Booster(model_file=str(model_path))
        elif flavor == "cat":
            from catboost import CatBoostRegressor

            model = CatBoostRegressor()
            model.load_model(str(model_path))
        elif flavor == "xgb":
            import xgboost as xgb

            model = xgb.Booster()
            model.load_model(str(model_path))
        else:
            raise ValueError(f"Unsupported model flavor in champion.json: {flavor}")

        self.source = f"local:{model_path.name}"
        return model, meta

    def load_champion(self) -> dict[str, Any]:
        cfg = load_config()
        self.paths = get_paths(cfg)
        self._ensure_con()

        prefer_mlflow = os.getenv("USE_MLFLOW", "false").lower() in ("1", "true", "yes")
        if prefer_mlflow:
            try:
                model, meta = self._load_from_mlflow(cfg)
            except Exception as exc:
                print(
                    f"[Warning] MLflow load failed ({exc}); falling back to local disk."
                )
                model, meta = self._load_from_local()
        else:
            model, meta = self._load_from_local()

        self.meta = meta
        self.model = model
        return meta

    def ensure_loaded(self):
        if self.model is None or self.meta is None:
            self.load_champion()

    def health(self) -> dict[str, Any]:
        if self.meta is None or self.model is None:
            return {
                "status": "no_model_loaded",
                "source": self.source,
                "champion": None,
            }
        m = self.meta
        return {
            "status": "ok",
            "source": self.source,
            "champion": {
                "run": m.get("run"),
                "candidate": m.get("candidate"),
                "flavor": m.get("flavor"),
                "model_file": m.get("model_file"),
                "trained_before": m.get("trained_before"),
                "rounds": m.get("rounds"),
                "features": m.get("features", []),
                "n_features": len(m.get("features", [])),
                "holdout_wape": m.get("holdout_wape", m.get("holdout", {}).get("wape")),
                "naive_15m_wape": m.get("naive_15m_wape"),
                "holdout": m.get("holdout", {}),
            },
        }

    def list_zones(self) -> list[dict[str, Any]]:
        self._ensure_con()
        csv_path = self.paths["EXT"] / "taxi_zone_lookup.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path).dropna(subset=["LocationID"])
            df["LocationID"] = df["LocationID"].astype(int)
            df = df[df["LocationID"].between(1, 263)].sort_values("LocationID")
            return [
                {
                    "id": int(r.LocationID),
                    "borough": str(r.Borough),
                    "zone": str(r.Zone),
                }
                for r in df.itertuples()
            ]
        return [{"id": i, "borough": "NYC", "zone": f"Zone {i}"} for i in range(1, 264)]

    def available_periods(self) -> dict[str, Any]:
        self._ensure_con()
        months = get_available_months(self.paths["FE"])
        years = sorted({y for y, _ in months})
        by_year: dict[int, list[int]] = {y: [] for y in years}
        for y, m in months:
            by_year[y].append(m)
        last_y, last_m = months[-1]
        next_start = pd.Timestamp(last_y, last_m, 1) + pd.offsets.MonthBegin(1)
        return {
            "years": years,
            "months_by_year": by_year,
            "default_future_start": next_start.strftime("%Y-%m-%d"),
        }

    def predict_records(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        self.ensure_loaded()
        feats = self.meta["features"]
        df = pd.DataFrame(records)
        missing = [f for f in feats if f not in df.columns]
        if missing:
            raise ValueError(f"Missing required features: {missing}")

        X = df[feats].to_numpy(dtype=np.float32)
        preds = model_predict(self.meta["flavor"], self.model, feats, X)
        return {
            "model": self.meta.get("run"),
            "flavor": self.meta.get("flavor"),
            "source": self.source,
            "predictions": [round(float(p), 3) for p in preds],
        }

    def predict_zone_history(
        self, zone: int, year: int, month: int, limit: int = 192
    ) -> dict[str, Any]:
        self.ensure_loaded()
        fe_path = part(self.paths["FE"], year, month)
        if not fe_path.exists():
            raise FileNotFoundError(f"Feature file not found for {year}-{month:02d}")

        feats = self.meta["features"]
        extra = ""
        if any(f in PROPHET_FEATS for f in feats):
            pf = self.paths["PFE"] / f"test_{year}" / "part.parquet"
            if not pf.exists():
                raise FileNotFoundError(f"Prophet features not found for {year}: {pf}")
            extra = f"LEFT JOIN read_parquet('{pf.as_posix()}') AS p USING (ts_15m)"

        df = self.con.execute(
            f"SELECT * FROM read_parquet('{fe_path.as_posix()}') {extra} "
            f"WHERE PULocationID={int(zone)} ORDER BY ts_15m"
        ).df()
        if df.empty:
            raise FileNotFoundError(
                f"No rows found for zone {zone} in {year}-{month:02d}"
            )

        df = df.tail(limit).reset_index(drop=True)
        X = df[feats].to_numpy(dtype=np.float32)
        y_true = df["pickups"].to_numpy(dtype=np.float32)
        y_pred = model_predict(self.meta["flavor"], self.model, feats, X)
        scores = metrics(y_true, y_pred)

        # Sanitize inf/-inf/nan (e.g., all-zero quiet zones like Jamaica Bay) for strict JSON
        safe_metrics = {
            k: (round(float(v), 3) if np.isfinite(v) else None)
            for k, v in scores.items()
        }

        return {
            "model": self.meta.get("run"),
            "source": self.source,
            "zone": zone,
            "year": year,
            "month": month,
            "n_rows": len(df),
            "metrics": safe_metrics,
            "series": [
                {"ts": str(ts), "y_true": float(yt), "y_pred": round(float(yp), 2)}
                for ts, yt, yp in zip(df["ts_15m"], y_true, y_pred)
            ],
        }

    def predict_future(
        self,
        zone: int,
        start: str | None = None,
        days: int = 7,
        lookback_weeks: int = 8,
    ) -> dict[str, Any]:
        """
        Future-date forecast ported from the notebook's `climatology_forecast()`:
        because future dates have no realized lag features, averages the last
        `lookback_weeks` weeks of history by (weekday, HH:MM).
        """
        self._ensure_con()

        # Prefer ZON (matches notebook); fall back to FE if ZON isn't present
        src_dir = (
            self.paths["ZON"]
            if any(self.paths["ZON"].glob("*/*.parquet"))
            else self.paths["FE"]
        )
        months = get_available_months(src_dir)
        files = sql_list([part(src_dir, y, m) for y, m in months[-3:]])

        hist = self.con.execute(
            f"SELECT ts_15m, pickups FROM read_parquet({files}) "
            f"WHERE PULocationID={int(zone)} ORDER BY ts_15m"
        ).df()
        if hist.empty:
            raise FileNotFoundError(
                f"No historical rows found for zone {zone} in {src_dir}"
            )

        hist_end = pd.Timestamp(hist["ts_15m"].max())
        hist = hist[
            hist["ts_15m"] > hist_end - pd.Timedelta(weeks=lookback_weeks)
        ].copy()

        hist["dow"] = hist["ts_15m"].dt.dayofweek
        hist["tod"] = hist["ts_15m"].dt.strftime("%H:%M")
        avg = (
            hist.groupby(["dow", "tod"])["pickups"]
            .mean()
            .rename("y_pred")
            .reset_index()
        )

        start_ts = (
            pd.Timestamp(start) if start else (hist_end + pd.Timedelta(minutes=15))
        )
        fut = pd.DataFrame(
            {"ts_15m": pd.date_range(start_ts, periods=96 * days, freq="15min")}
        )
        fut["dow"] = fut["ts_15m"].dt.dayofweek
        fut["tod"] = fut["ts_15m"].dt.strftime("%H:%M")
        out = fut.merge(avg, on=["dow", "tod"], how="left")
        out["y_pred"] = out["y_pred"].fillna(0.0).clip(lower=0.0)

        peak_idx = int(out["y_pred"].idxmax())
        return {
            "method": f"climatology_{lookback_weeks}w",
            "note": "Future slots have no realized lag features; uses trailing weekday+time average (matches notebook Stage 15).",
            "zone": zone,
            "start": str(start_ts),
            "days": days,
            "n_slots": len(out),
            "history_end": str(hist_end),
            "summary": {
                "total_expected_pickups": round(float(out["y_pred"].sum()), 1),
                "avg_per_15m": round(float(out["y_pred"].mean()), 2),
                "peak_pickups": round(float(out.loc[peak_idx, "y_pred"]), 2),
                "peak_ts": str(out.loc[peak_idx, "ts_15m"]),
            },
            "series": [
                {"ts": str(r.ts_15m), "y_pred": round(float(r.y_pred), 2)}
                for r in out.itertuples()
            ],
        }

    def sample_record(self, zone: int, year: int, month: int) -> dict[str, Any]:
        self.ensure_loaded()
        fe_path = part(self.paths["FE"], year, month)
        if not fe_path.exists():
            raise FileNotFoundError(f"Feature file not found for {year}-{month:02d}")

        feats = self.meta["features"]
        extra = ""
        if any(f in PROPHET_FEATS for f in feats):
            pf = self.paths["PFE"] / f"test_{year}" / "part.parquet"
            if pf.exists():
                extra = f"LEFT JOIN read_parquet('{pf.as_posix()}') AS p USING (ts_15m)"

        row = self.con.execute(
            f"SELECT * FROM read_parquet('{fe_path.as_posix()}') {extra} "
            f"WHERE PULocationID={int(zone)} ORDER BY ts_15m DESC LIMIT 1"
        ).df()
        if row.empty:
            raise FileNotFoundError("No matching row found")

        record = {
            f: (None if pd.isna(row.iloc[0][f]) else round(float(row.iloc[0][f]), 4))
            for f in feats
        }
        return {
            "records": [record],
            "actual_pickups": float(row.iloc[0]["pickups"]),
            "ts": str(row.iloc[0]["ts_15m"]),
        }
