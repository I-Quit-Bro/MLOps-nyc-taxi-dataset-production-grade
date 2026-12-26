import argparse
import re
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import requests

from utils import (
    BASE_FEATS,
    LAGS,
    ROLLS,
    connect_duckdb,
    copy_to,
    get_paths,
    load_config,
    part,
    sql_list,
)

def discover_raw_files(raw_dir: Path):
    def _scan(colour):
        out = {}
        for f in (raw_dir / colour).glob("*/*.parquet"):
            hit = re.search(r"(\d{4})-(\d{2})", f.name)
            if hit:
                out[(int(hit[1]), int(hit[2]))] = f
        return out

    yellow, green = _scan("yellow"), _scan("green")
    assert yellow, f"No yellow taxi parquet files found under {raw_dir}"
    months = sorted(set(yellow) | set(green))
    print(f"Yellow: {len(yellow)} files | Green: {len(green)} files | {months[0]} -> {months[-1]}")
    mismatch = sorted(set(yellow) ^ set(green))
    if mismatch:
        print("WARNING: months with only one colour:", mismatch)
    return yellow, green, months


# =====================================================================
# PIPELINE STAGES
# =====================================================================
def build_demand_15m(con, yellow, green, months, dem_dir: Path, force: bool):
    if not any(force or not part(dem_dir, y, m).exists() for y, m in months):
        print("Demand 15m already built.")
        return
    sources = []
    for files, col in [(yellow, "tpep_pickup_datetime"), (green, "lpep_pickup_datetime")]:
        if files:
            sources.append(
                f"SELECT CAST({col} AS TIMESTAMP) AS ts, CAST(PULocationID AS INTEGER) AS PULocationID "
                f"FROM read_parquet({sql_list(files.values())}, union_by_name=true)"
            )
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE agg AS
        SELECT time_bucket(INTERVAL '15 minutes', ts) AS ts_15m, PULocationID, COUNT(*)::INTEGER AS pickups
        FROM ({' UNION ALL '.join(sources)})
        WHERE PULocationID BETWEEN 1 AND 263
        GROUP BY 1, 2
    """)
    for y, m in months:
        copy_to(
            con,
            f"SELECT * FROM agg WHERE year(ts_15m)={y} AND month(ts_15m)={m} ORDER BY ts_15m, PULocationID",
            part(dem_dir, y, m),
        )
    con.execute("DROP TABLE agg")
    print("Stage 3 complete: Demand 15m ready.")


def build_zoned_grid(con, months, ext_dir: Path, dem_dir: Path, zon_dir: Path, force: bool, zone_lookup_url: str):
    zone_csv = ext_dir / "taxi_zone_lookup.csv"
    if not zone_csv.exists():
        r = requests.get(zone_lookup_url, timeout=60)
        r.raise_for_status()
        zone_csv.write_bytes(r.content)
    con.execute(f"CREATE OR REPLACE TEMP TABLE taxi_zone AS SELECT * FROM read_csv_auto('{zone_csv.as_posix()}')")

    for y, m in months:
        out_path = part(zon_dir, y, m)
        if not force and out_path.exists():
            continue
        start = pd.Timestamp(y, m, 1)
        end = start + pd.offsets.MonthBegin(1)
        copy_to(
            con,
            f"""
            WITH grid AS (
                SELECT t.ts_15m, z.PULocationID
                FROM range(TIMESTAMP '{start}', TIMESTAMP '{end}', INTERVAL 15 MINUTE) t(ts_15m)
                CROSS JOIN range(1, 264) z(PULocationID)
            )
            SELECT g.ts_15m, g.PULocationID::INTEGER AS PULocationID,
                   COALESCE(d.pickups, 0)::INTEGER AS pickups, z.Borough, z.Zone
            FROM grid g
            LEFT JOIN read_parquet('{part(dem_dir, y, m).as_posix()}') d
              ON d.ts_15m = g.ts_15m AND d.PULocationID = g.PULocationID
            LEFT JOIN taxi_zone z ON z.LocationID = g.PULocationID
            ORDER BY 1, 2
            """,
            out_path,
        )
    print("Stage 4 complete: Zoned grid ready.")


def build_holidays(con, months, zon_dir: Path, hol_dir: Path, force: bool) -> pd.DataFrame:
    years = sorted({y for y, _ in months})
    us_ny = holidays.country_holidays("US", subdiv="NY", years=years)
    hol_df = pd.DataFrame({"d": pd.to_datetime(list(us_ny.keys())), "name": list(us_ny.values())})
    con.register("hol_df", hol_df)

    for y, m in months:
        out_path = part(hol_dir, y, m)
        if not force and out_path.exists():
            continue
        copy_to(
            con,
            f"""
            SELECT z.*,
                   (h.d IS NOT NULL)::TINYINT AS is_holiday,
                   (month(z.ts_15m)=12 AND day(z.ts_15m)=24)::TINYINT AS is_xmas_eve,
                   (month(z.ts_15m)=12 AND day(z.ts_15m)=31)::TINYINT AS is_newyear_eve
            FROM read_parquet('{part(zon_dir, y, m).as_posix()}') z
            LEFT JOIN (SELECT DISTINCT CAST(d AS DATE) AS d FROM hol_df) h
              ON CAST(z.ts_15m AS DATE) = h.d
            """,
            out_path,
        )
    print("Stage 5 complete: Holiday features ready.")
    return hol_df


def build_weather(con, months, ext_dir: Path, hol_dir: Path, enr_dir: Path, force: bool):
    wx_path = ext_dir / "weather_hourly.parquet"
    first = pd.Timestamp(*months[0], 1) - pd.Timedelta(days=2)
    last = pd.Timestamp(*months[-1], 1) + pd.offsets.MonthEnd(1) + pd.Timedelta(days=1)

    if force or not wx_path.exists():
        r = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            timeout=180,
            params={
                "latitude": 40.78,
                "longitude": -73.97,
                "timezone": "UTC",
                "start_date": first.strftime("%Y-%m-%d"),
                "end_date": last.strftime("%Y-%m-%d"),
                "hourly": "temperature_2m,precipitation,wind_speed_10m,pressure_msl",
            },
        )
        r.raise_for_status()
        wx = pd.DataFrame(r.json()["hourly"]).rename(
            columns={
                "temperature_2m": "temp",
                "precipitation": "prcp",
                "wind_speed_10m": "wspd",
                "pressure_msl": "pres",
            }
        )
        wx["ts_local"] = (
            pd.to_datetime(wx.pop("time"))
            .dt.tz_localize("UTC")
            .dt.tz_convert("America/New_York")
            .dt.tz_localize(None)
        )
        wx = wx.drop_duplicates("ts_local").sort_values("ts_local").dropna()
        wx.to_parquet(wx_path, index=False)

    for y, m in months:
        out_path = part(enr_dir, y, m)
        if not force and out_path.exists():
            continue
        copy_to(
            con,
            f"""
            SELECT d.* EXCLUDE (wx_key), w.temp, w.prcp, w.wspd, w.pres
            FROM (
                SELECT *, ts_15m - INTERVAL 1 HOUR AS wx_key
                FROM read_parquet('{part(hol_dir, y, m).as_posix()}')
            ) d
            ASOF LEFT JOIN read_parquet('{wx_path.as_posix()}') w ON d.wx_key >= w.ts_local
            ORDER BY d.ts_15m, d.PULocationID
            """,
            out_path,
        )
    print("Stage 6 complete: Weather features ready.")


def build_lag_features(con, months, enr_dir: Path, fe_dir: Path, force: bool):
    lag_sql = ", ".join(f"LAG(pickups,{k}) OVER w AS lag_{k}" for k in LAGS)
    roll_sql = ", ".join(
        f"AVG(pickups) OVER (PARTITION BY PULocationID ORDER BY ts_15m "
        f"ROWS BETWEEN {n} PRECEDING AND 1 PRECEDING) AS {c}"
        for c, n in ROLLS.items()
    )
    four_sql = [
        f"{fn}(2*pi()*{k}*((CAST(epoch(ts_15m) AS BIGINT)//900) % {period})/{period}) AS {prefix}_{fn}{k}"
        for prefix, period in [("day", 96), ("week", 672)]
        for k in (1, 2, 3)
        for fn in ("sin", "cos")
    ]

    for y, m in months:
        out_path = part(fe_dir, y, m)
        if not force and out_path.exists():
            continue
        start = pd.Timestamp(y, m, 1)
        prev = start - pd.offsets.MonthBegin(1)
        files = [part(enr_dir, a, b) for a, b in [(prev.year, prev.month), (y, m)] if (a, b) in months]
        copy_to(
            con,
            f"""
            WITH src AS (
                SELECT * FROM read_parquet({sql_list(files)})
                WHERE ts_15m >= TIMESTAMP '{start - pd.Timedelta(days=8)}'
            ),
            lagged AS (
                SELECT *, {lag_sql}, {roll_sql} FROM src
                WINDOW w AS (PARTITION BY PULocationID ORDER BY ts_15m)
            )
            SELECT *, {y} AS year, {m} AS month, hour(ts_15m) AS hour,
                   isodow(ts_15m)-1 AS dow, (isodow(ts_15m) >= 6)::TINYINT AS is_weekend,
                   {", ".join(four_sql)}
            FROM lagged
            WHERE ts_15m >= TIMESTAMP '{start}' AND lag_{max(LAGS)} IS NOT NULL
            ORDER BY ts_15m, PULocationID
            """,
            out_path,
        )
    print(f"Stage 7 complete: {len(BASE_FEATS)} base features ready.")


def verify_no_leakage(con, months, fe_dir: Path):
    y, m = months[-1]
    s = con.execute(
        f"SELECT ts_15m, pickups, lag_1, roll_mean_1h FROM read_parquet('{part(fe_dir, y, m).as_posix()}') "
        f"WHERE PULocationID=161 ORDER BY ts_15m"
    ).df()
    assert np.allclose(s["lag_1"].iloc[1:], s["pickups"].shift(1).iloc[1:])
    assert np.allclose(s["roll_mean_1h"].iloc[4:], s["pickups"].shift(1).rolling(4).mean().iloc[4:])
    print("Leakage check passed: lag_1 and roll_mean_1h match strictly earlier rows.")


def build_prophet_features(con, months, hol_df: pd.DataFrame, zon_dir: Path, pfe_dir: Path, force: bool):
    from prophet import Prophet

    years = sorted({y for y, _ in months})
    assert len(years) >= 3, "Need at least 3 years: train, CV test, holdout"
    target_years = years[1:]  # CV years + Holdout

    city = con.execute(
        f"SELECT ts_15m AS ds, SUM(pickups)::DOUBLE AS y "
        f"FROM read_parquet({sql_list([part(zon_dir, a, b) for a, b in months])}) "
        f"GROUP BY 1 ORDER BY 1"
    ).df()
    hdays = hol_df.rename(columns={"d": "ds", "name": "holiday"})

    for yr in target_years:
        out_path = pfe_dir / f"test_{yr}" / "part.parquet"
        if not force and out_path.exists():
            continue
        cutoff = pd.Timestamp(yr, 1, 1)
        hist = city[city["ds"] < cutoff]
        model = Prophet(
            growth="flat",
            holidays=hdays,
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=bool((hist["ds"].max() - hist["ds"].min()).days >= 730),
            uncertainty_samples=0,
        )
        model.fit(hist)
        fc = model.predict(city.loc[city["ds"] < pd.Timestamp(yr + 1, 1, 1), ["ds"]])
        out = pd.DataFrame({"ts_15m": fc["ds"].astype("datetime64[us]")})
        for name in ["yhat", "daily", "weekly", "yearly"]:
            out[f"prophet_{name}"] = fc[name] if name in fc else 0.0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(out_path, index=False)
        print(f"Prophet for {yr}: fitted on data up to {hist['ds'].max()}")


def main():
    parser = argparse.ArgumentParser(description="Build NYC Taxi 15-min features")
    parser.add_argument("--force", action="store_true", help="Rebuild all parquet files")
    parser.add_argument("--skip-prophet", action="store_true", help="Skip Prophet feature generation")
    args = parser.parse_args()

    cfg = load_config()
    paths = get_paths(cfg)
    con = connect_duckdb(paths["TMP"])
    yellow, green, months = discover_raw_files(paths["RAW"])

    build_demand_15m(con, yellow, green, months, paths["DEM"], args.force)
    build_zoned_grid(con, months, paths["EXT"], paths["DEM"], paths["ZON"], args.force, cfg["data_sources"]["zone_lookup_url"])
    hol_df = build_holidays(con, months, paths["ZON"], paths["HOL"], args.force)
    build_weather(con, months, paths["EXT"], paths["HOL"], paths["ENR"], args.force)
    build_lag_features(con, months, paths["ENR"], paths["FE"], args.force)
    verify_no_leakage(con, months, paths["FE"])

    if not args.skip_prophet:
        build_prophet_features(con, months, hol_df, paths["ZON"], paths["PFE"], args.force)


if __name__ == "__main__":
    main()