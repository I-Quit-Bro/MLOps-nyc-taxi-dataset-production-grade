import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(dotenv_path=HERE / ".env" if (HERE / ".env").exists() else None)

from utils import (
    FEAT_MAP,
    connect_duckdb,
    get_paths,
    load_config,
    part,
)


def _find_feature_root(paths: dict[str, Path]) -> Path:
    """
    Pick the richest full feature directory that actually has parquet files.
    Prefer `FE` (data/features/fe_all) over `PFE` (fe_prophet only holds 4 Prophet cols).
    """
    for key in ("FE", "ENR", "HOL", "ZON", "DEM", "PFE"):
        root = paths[key]
        if root.exists() and any(root.rglob("*.parquet")):
            return root
    raise FileNotFoundError(
        "No feature parquet files found under data/features/ or data/processed/."
    )


def _detect_time_filter_sql(
    con: duckdb.DuckDBPyConnection, parquet_path: Path, months: list[int]
) -> str:
    """
    Build a DuckDB WHERE clause filtering a yearly parquet to the requested month numbers.
    """
    p_str = parquet_path.as_posix().replace("'", "''")
    cols_df = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p_str}')").df()
    col_names = list(cols_df["column_name"])
    col_types = dict(zip(cols_df["column_name"], cols_df["column_type"].str.upper()))

    m_list = ",".join(str(int(m)) for m in months)

    if "month" in col_names and any(
        t in col_types["month"] for t in ("INT", "FLOAT", "DOUBLE", "DECIMAL")
    ):
        return f"CAST(month AS INTEGER) IN ({m_list})"

    for ts_col in (
        "ts",
        "ds",
        "timestamp",
        "bucket_ts",
        "pickup_datetime",
        "tpep_pickup_datetime",
        "time",
        "datetime",
        "date",
    ):
        if ts_col in col_names:
            return f"EXTRACT(MONTH FROM CAST(\"{ts_col}\" AS TIMESTAMP)) IN ({m_list})"

    for col, ctype in col_types.items():
        if "TIMESTAMP" in ctype or ctype == "DATE":
            return f"EXTRACT(MONTH FROM \"{col}\") IN ({m_list})"

    raise ValueError(
        f"Could not find a month or timestamp column in {parquet_path}. "
        f"Available columns: {col_names}"
    )


def _load_months_sample(
    con: duckdb.DuckDBPyConnection,
    root: Path,
    year_months: list[tuple[int, int]],
    max_rows: int,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Load rows for the given (year, month) pairs, reproducibly capped at `max_rows`.
    Supports both:
      1. Monthly layout: <root>/<year>/<year>-<mm>.parquet  (e.g. fe_all/2024/2024-01.parquet)
      2. Yearly layout:  <root>/test_<year>/part.parquet    (e.g. fe_prophet/test_2024/part.parquet)
    """
    # 1. Check monthly layout first (matches fe_all/2022..2025)
    monthly_files = [part(root, y, m) for y, m in year_months if part(root, y, m).exists()]
    queries: list[str] = []

    if monthly_files:
        file_list = (
            "["
            + ",".join("'" + p.as_posix().replace("'", "''") + "'" for p in monthly_files)
            + "]"
        )
        queries.append(f"SELECT * FROM read_parquet({file_list}, union_by_name=true)")
    else:
        # 2. Fallback to yearly layout (test_<year>/part.parquet)
        months_by_year: dict[int, list[int]] = {}
        for y, m in year_months:
            months_by_year.setdefault(int(y), []).append(int(m))
        for y, months in sorted(months_by_year.items()):
            yearly_file = root / f"test_{y}" / "part.parquet"
            if yearly_file.exists():
                p_str = yearly_file.as_posix().replace("'", "''")
                where = _detect_time_filter_sql(con, yearly_file, months)
                queries.append(f"SELECT * FROM read_parquet('{p_str}') WHERE {where}")

    if not queries:
        return pd.DataFrame()

    combined = " UNION ALL BY NAME ".join(queries)
    count = con.execute(f"SELECT COUNT(*) FROM ({combined})").fetchone()[0]
    if count == 0:
        return pd.DataFrame()

    if count > max_rows:
        frac = min(1.0, max_rows / float(count))
        df = con.execute(
            f"SELECT * FROM ({combined}) USING SAMPLE {frac * 100:.4f}% (bernoulli, {seed})"
        ).df()
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)
        return df

    return con.execute(combined).df()


def _select_drift_columns(
    ref_df: pd.DataFrame, cur_df: pd.DataFrame, cfg: dict
) -> list[str]:
    """Choose shared numeric feature columns (plus target if present) for Evidently."""
    default_feats = cfg.get("pipeline", {}).get("default_features", "no_weather_prophet")
    preferred = list(FEAT_MAP.get(default_feats, []))

    # Include target column if present so target/demand drift is tracked alongside features
    for target_col in ("y", "demand", "pickups", "target"):
        if target_col in ref_df.columns and target_col in cur_df.columns:
            if target_col not in preferred:
                preferred.insert(0, target_col)
            break

    shared_numeric = []
    for col in preferred:
        if col in ref_df.columns and col in cur_df.columns:
            if pd.api.types.is_numeric_dtype(ref_df[col]) and pd.api.types.is_numeric_dtype(
                cur_df[col]
            ):
                if ref_df[col].nunique(dropna=True) > 1 or cur_df[col].nunique(dropna=True) > 1:
                    shared_numeric.append(col)

    if shared_numeric:
        return shared_numeric

    return [
        col
        for col in ref_df.columns
        if col in cur_df.columns
        and pd.api.types.is_numeric_dtype(ref_df[col])
        and pd.api.types.is_numeric_dtype(cur_df[col])
    ]


def _extract_drift_summary(report_dict: dict, total_cols: int) -> dict:
    """
    Parse Evidently 0.7+ (metrics[].value) and legacy 0.4-0.6 (metrics[].result) JSON shapes.
    """
    drifted_cols: list[str] = []
    drift_share: float | None = None
    drifted_count: int | None = None

    for metric in report_dict.get("metrics", []):
        metric_name = str(metric.get("metric_name", "") or metric.get("metric_id", ""))
        m_cfg = metric.get("config", {}) if isinstance(metric.get("config"), dict) else {}
        val = metric.get("value")

        # Evidently 0.7+: DriftedColumnsCount -> {"count": ..., "share": ...}
        if isinstance(val, dict) and "share" in val and "count" in val:
            drift_share = float(val["share"])
            drifted_count = int(val["count"])
            continue

        # Evidently 0.7+: ValueDrift(column=...) -> numeric score/p-value
        if "ValueDrift" in metric_name and isinstance(val, (int, float)):
            col = m_cfg.get("column")
            if not col:
                match = re.search(r"column=([^,)]+)", metric_name)
                if match:
                    col = match.group(1).strip()
            threshold = m_cfg.get("threshold")
            method = str(m_cfg.get("method", "")).lower()
            if col:
                # For distance-based methods (wasserstein/psi/jensenshannon/hellinger),
                # higher >= threshold means drift. For p-value methods (ks/chisquare),
                # lower < threshold means drift.
                is_distance = any(
                    k in method
                    for k in ("wasserstein", "psi", "jensenshannon", "kl_div", "hellinger")
                )
                if threshold is not None:
                    is_drift = float(val) >= float(threshold) if is_distance else float(val) < float(threshold)
                else:
                    is_drift = float(val) < 0.05
                if is_drift:
                    drifted_cols.append(col)

        # Legacy Evidently 0.4-0.6 format
        res = metric.get("result")
        if isinstance(res, dict):
            if "share_of_drifted_columns" in res:
                drift_share = float(res["share_of_drifted_columns"])
            if "number_of_drifted_columns" in res:
                drifted_count = int(res["number_of_drifted_columns"])
            if "drift_by_columns" in res and isinstance(res["drift_by_columns"], dict):
                drifted_cols = [
                    name
                    for name, info in res["drift_by_columns"].items()
                    if isinstance(info, dict) and info.get("drift_detected")
                ]

    if drift_share is None and total_cols > 0:
        drift_share = len(drifted_cols) / float(total_cols)
    if drifted_count is None:
        drifted_count = len(drifted_cols)

    return {
        "drifted_columns": drifted_count,
        "total_columns": total_cols,
        "drift_share": round(float(drift_share or 0.0), 4),
        "drifted_feature_names": sorted(set(drifted_cols)),
    }


def _run_evidently_report(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    html_path: Path,
    json_path: Path,
) -> dict:
    """Run Evidently DataDriftPreset using v0.7+ API with fallback for v0.4-0.6."""
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report([DataDriftPreset()])
        evaluation = report.run(current_data=cur_df, reference_data=ref_df)
        evaluation.save_html(str(html_path))
        report_dict = evaluation.dict()
    except ImportError:
        from evidently.metric_preset import DataDriftPreset  # type: ignore
        from evidently.report import Report  # type: ignore

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_df, current_data=cur_df)
        report.save_html(str(html_path))
        report_dict = report.as_dict()

    json_path.write_text(json.dumps(report_dict, indent=2, default=str), encoding="utf-8")
    return _extract_drift_summary(report_dict, total_cols=len(ref_df.columns))


def _parse_ref_years(raw: str | list[int] | None, current_year: int) -> list[int]:
    if raw is None:
        return [current_year - 1]
    if isinstance(raw, list):
        return [int(y) for y in raw if int(y) < current_year]
    return [int(y.strip()) for y in str(raw).split(",") if y.strip() and int(y.strip()) < current_year]


def run_evidently_drift(
    year: int = 2025,
    ref_year: int | None = None,
    ref_years: list[int] | None = None,
    drift_mode: str | None = None,
    month: int | None = None,
    dev: bool = False,
    cfg: dict | None = None,
) -> dict:
    """
    Run Evidently AI data drift analysis.
    Modes:
      - `yoy` (default): compare each month `YYYY-MM` against the SAME month across
        prior `ref_years` (e.g., 2025-01 vs 2022-01 + 2023-01 + 2024-01) to avoid
        false positives from seasonality.
      - `q4`: compare each month `YYYY-MM` against Q4 (last `drift_ref_months`) of `ref_year`.
    Saves HTML/JSON reports under artifacts/reports/.
    """
    if cfg is None:
        cfg = load_config(dev=dev)
    paths = get_paths(cfg)
    m_cfg = cfg.get("monitor", {})

    mode = str(drift_mode or m_cfg.get("drift_mode", "yoy")).lower()
    resolved_ref_years = (
        ref_years
        if ref_years is not None
        else _parse_ref_years(m_cfg.get("drift_ref_years"), year)
    )
    resolved_ref_year = int(
        ref_year if ref_year is not None else m_cfg.get("drift_ref_year", year - 1)
    )
    ref_months_n = int(m_cfg.get("drift_ref_months", 3))
    ref_cap = int(m_cfg.get("drift_ref_cap", 250000))
    cur_cap = int(m_cfg.get("drift_cur_cap", 100000))
    drift_threshold = float(m_cfg.get("drift_share_threshold", 0.7))

    if dev:
        ref_cap = min(ref_cap, 25000)
        cur_cap = min(cur_cap, 15000)

    cur_months = [month] if month is not None else list(range(1, 13))
    feat_root = _find_feature_root(paths)
    reports_dir = paths["REPORTS"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    con = connect_duckdb(paths["TMP"])
    try:
        print(
            f"[Drift] Mode: {mode} | Feature source: {feat_root} | "
            f"caps: ref={ref_cap:,}, cur={cur_cap:,}"
        )

        monthly_results: list[dict] = []
        any_drift = False
        q4_ref_raw: pd.DataFrame | None = None
        q4_yms = [(resolved_ref_year, m) for m in range(13 - ref_months_n, 13)]

        for cur_m in cur_months:
            label = f"{year}-{cur_m:02d}"
            cur_raw = _load_months_sample(
                con, feat_root, [(year, cur_m)], max_rows=cur_cap
            )
            if cur_raw.empty:
                print(f"[Drift {label}] Skipped — no rows found.")
                continue

            if mode == "yoy":
                ref_yms = [(y, cur_m) for y in resolved_ref_years]
                ref_raw = _load_months_sample(con, feat_root, ref_yms, max_rows=ref_cap)
            else:
                ref_yms = q4_yms
                if q4_ref_raw is None:
                    q4_ref_raw = _load_months_sample(con, feat_root, q4_yms, max_rows=ref_cap)
                ref_raw = q4_ref_raw

            if ref_raw.empty:
                print(f"[Drift {label}] Skipped — no reference rows for {ref_yms}.")
                continue

            cols = _select_drift_columns(ref_raw, cur_raw, cfg)
            ref_df = ref_raw[cols].replace([np.inf, -np.inf], np.nan)
            cur_df = cur_raw[cols].replace([np.inf, -np.inf], np.nan)

            html_path = reports_dir / f"drift_{label}.html"
            json_path = reports_dir / f"drift_{label}.json"

            stats = _run_evidently_report(ref_df, cur_df, html_path, json_path)
            drifted = stats["drift_share"] >= drift_threshold
            any_drift = any_drift or drifted

            ref_labels = [f"{y}-{m:02d}" for y, m in ref_yms]
            record = {
                "period": label,
                "mode": mode,
                "reference_window": ref_labels,
                "ref_rows": int(len(ref_df)),
                "cur_rows": int(len(cur_df)),
                "drift_detected": drifted,
                "threshold": drift_threshold,
                "html_report": str(html_path.name),
                "json_report": str(json_path.name),
                **stats,
            }
            monthly_results.append(record)

            status = "DRIFT" if drifted else "OK"
            print(
                f"[Drift {label}] {status} | ref={ref_labels} | "
                f"share={stats['drift_share']:.2%} "
                f"({stats['drifted_columns']}/{stats['total_columns']} cols) | "
                f"threshold={drift_threshold:.0%} | report={html_path.name}"
            )
    finally:
        con.close()

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "feature_source": str(feat_root),
        "reference_years": resolved_ref_years if mode == "yoy" else [resolved_ref_year],
        "reference_cap": ref_cap,
        "current_year": year,
        "current_cap": cur_cap,
        "drift_share_threshold": drift_threshold,
        "drift_detected": any_drift,
        "months_checked": len(monthly_results),
        "months": monthly_results,
    }
    summary_path = reports_dir / f"drift_summary_{year}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Drift] Saved summary to {summary_path}")
    return summary


def check_health(year: int, dev: bool = False, cfg: dict | None = None) -> bool:
    """
    Return True if @champion WAPE is healthy on `year`, False if degraded.
    Reads the holdout evaluation metrics saved by promote.py.
    """
    if cfg is None:
        cfg = load_config(dev=dev)
    paths = get_paths(cfg)
    meta_path = paths["MODELS"] / "champion.json"

    if not meta_path.exists():
        print(f"No champion metadata found at {meta_path}")
        return False

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    cand_wape = meta.get("holdout_wape")
    if cand_wape is None:
        cand_wape = meta.get("holdout", {}).get("wape")
    if cand_wape is None:
        cand_wape = meta.get("metrics", {}).get("wape")

    naive_wape = meta.get("naive_15m_wape")

    print(f"[Monitor {year}] Champion WAPE: {cand_wape} | naive_15m WAPE: {naive_wape}")

    if cand_wape is not None and naive_wape is not None:
        healthy = float(cand_wape) < float(naive_wape)
    else:
        wape_threshold = float(cfg.get("monitor", {}).get("wape_alert_pct", 28.0))
        healthy = cand_wape is not None and float(cand_wape) < wape_threshold

    print(f"[Monitor {year}] WAPE Status: {'HEALTHY' if healthy else 'DEGRADED'}")
    return healthy


def main():
    parser = argparse.ArgumentParser(
        description="Monitor @champion model health and Evidently AI data drift"
    )
    parser.add_argument("--year", type=int, default=2025, help="Current year to replay")
    parser.add_argument(
        "--drift-mode",
        choices=["yoy", "q4"],
        default=None,
        help="yoy = same month across prior years (default); q4 = Q4 of ref-year",
    )
    parser.add_argument(
        "--ref-years",
        type=str,
        default=None,
        help="Comma-separated reference years for yoy mode (e.g. 2022,2023,2024)",
    )
    parser.add_argument(
        "--ref-year",
        type=int,
        default=None,
        help="Single reference year for q4 mode",
    )
    parser.add_argument(
        "--month",
        type=int,
        default=None,
        choices=range(1, 13),
        help="Optional single month (1-12) instead of full 12-month replay",
    )
    parser.add_argument(
        "--skip-drift",
        action="store_true",
        help="Run only the champion WAPE check without Evidently drift analysis",
    )
    parser.add_argument("--dev", action="store_true")
    parser.add_argument(
        "--no-retrain",
        action="store_true",
        help="Passed by pipeline.py to avoid recursion",
    )
    args = parser.parse_args()

    cfg = load_config(dev=args.dev)
    wape_ok = check_health(year=args.year, dev=args.dev, cfg=cfg)

    drift_ok = True
    if not args.skip_drift:
        parsed_ref_years = (
            _parse_ref_years(args.ref_years, args.year) if args.ref_years else None
        )
        summary = run_evidently_drift(
            year=args.year,
            ref_year=args.ref_year,
            ref_years=parsed_ref_years,
            drift_mode=args.drift_mode,
            month=args.month,
            dev=args.dev,
            cfg=cfg,
        )
        drift_ok = not summary["drift_detected"]
        print(
            f"[Monitor {args.year}] Drift Status: "
            f"{'HEALTHY' if drift_ok else 'DRIFT DETECTED'}"
        )

    overall_ok = wape_ok and drift_ok
    print(f"[Monitor {args.year}] Overall: {'HEALTHY' if overall_ok else 'ALERT'}")
    sys.exit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
