import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(dotenv_path=HERE / ".env" if (HERE / ".env").exists() else None)

from prefect import flow, task

from utils import get_paths, load_config

DEFAULT_RETRAIN_COOLDOWN_HOURS = 24


def _run_cmd(cmd: list[str], check: bool = True) -> int:
    print(f"Running: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=HERE, check=check)
    return res.returncode


def _get_cooldown_hours() -> float:
    return float(
        load_config()
        .get("monitor", {})
        .get("retrain_cooldown_hours", DEFAULT_RETRAIN_COOLDOWN_HOURS)
    )


def _retrain_cooldown_active(
    cooldown_hours: float | None = None,
) -> tuple[bool, str]:
    if cooldown_hours is None:
        cooldown_hours = _get_cooldown_hours()

    state_file = get_paths()["REPORTS"] / "last_retrain.json"
    if not state_file.exists():
        return False, "No previous retrain recorded."

    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        last_ts = datetime.fromisoformat(data["timestamp"])
        if last_ts.tzinfo is None:
            last_ts = last_ts.replace(tzinfo=timezone.utc)
    except (json.JSONDecodeError, KeyError, ValueError):
        return False, "Unreadable last_retrain.json; allowing retrain."

    remaining = timedelta(hours=cooldown_hours) - (datetime.now(timezone.utc) - last_ts)
    if remaining.total_seconds() > 0:
        mins = int(remaining.total_seconds() // 60)
        return (
            True,
            f"Cooldown active ({mins} min remaining; last retrain at {last_ts.isoformat()}).",
        )
    return False, f"Cooldown expired (last retrain at {last_ts.isoformat()})."


def _record_retrain(reason: str = "drift_detected") -> Path:
    state_file = get_paths()["REPORTS"] / "last_retrain.json"
    state_file.write_text(
        json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "reason": reason,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return state_file


@task(retries=1, retry_delay_seconds=10)
def build_features():
    _run_cmd([sys.executable, str(HERE / "features.py")])


@task(retries=1, retry_delay_seconds=10)
def train_models(
    candidate: str | None = None,
    features: str = "no_weather_prophet",
    dev: bool = False,
):
    cmd = [sys.executable, str(HERE / "train.py")]
    if candidate:
        cmd += ["--candidate", candidate, "--features", features]
    else:
        cmd += ["--run-all", "--tune", "--trials", "15"]
    if dev:
        cmd.append("--dev")
    _run_cmd(cmd)


@task
def promote_champion(dev: bool = False):
    cmd = [sys.executable, str(HERE / "promote.py")] + (["--dev"] if dev else [])
    _run_cmd(cmd)


@task
def monitor_champion(
    year: int = 2025,
    ref_year: int | None = None,
    month: int | None = None,
    skip_drift: bool = False,
    dev: bool = False,
    no_retrain: bool = False,
) -> bool:
    cmd = [sys.executable, str(HERE / "monitor.py"), "--year", str(year)]
    if ref_year is not None:
        cmd += ["--ref-year", str(ref_year)]
    if month is not None:
        cmd += ["--month", str(month)]
    if skip_drift:
        cmd.append("--skip-drift")
    if dev:
        cmd.append("--dev")
    if no_retrain:
        cmd.append("--no-retrain")
    code = _run_cmd(cmd, check=False)
    return code == 0  # True = healthy, False = degradation or drift alert


@task
def rollback_champion(target_alias: str = "previous_champion") -> bool:
    from promote import rollback_champion as _rollback

    return _rollback(target_alias=target_alias)


@flow(name="nyc-taxi-mlops")
def nyc_taxi_flow(
    candidate: str | None = None,
    features: str = "no_weather_prophet",
    monitor_year: int = 2025,
    ref_year: int | None = None,
    month: int | None = None,
    skip_drift: bool = False,
    dev: bool = False,
    no_retrain: bool = False,
):
    build_features()
    train_models(candidate=candidate, features=features, dev=dev)
    promote_champion(dev=dev)
    healthy = monitor_champion(
        year=monitor_year,
        ref_year=ref_year,
        month=month,
        skip_drift=skip_drift,
        dev=dev,
        no_retrain=no_retrain,
    )
    if not healthy and not no_retrain:
        cooldown_active, msg = _retrain_cooldown_active()
        if cooldown_active:
            print(f"Skipping retrain: {msg}")
            return
        print("Monitor alerted degradation/drift — retraining...")
        _record_retrain(reason="nyc_taxi_flow_drift")
        train_models(
            candidate=candidate,
            features=features,
            dev=dev,
        )
        promote_champion(dev=dev)
        if not monitor_champion(
            year=monitor_year,
            ref_year=ref_year,
            month=month,
            skip_drift=skip_drift,
            dev=dev,
            no_retrain=True,
        ):
            print(
                "Still unhealthy after retrain — rolling back to @previous_champion..."
            )
            if not rollback_champion(target_alias="previous_champion"):
                print("@previous_champion failed — falling back to @default_safe...")
                rollback_champion(target_alias="default_safe")


@flow(name="nyc-taxi-monitor")
def monitor_flow(
    year: int = 2025,
    ref_year: int | None = None,
    month: int | None = None,
    skip_drift: bool = False,
    candidate: str | None = None,
    features: str = "no_weather_prophet",
    dev: bool = False,
    auto_retrain: bool = True,
) -> bool:
    """
    Standalone scheduled monitoring flow:
    Runs WAPE health check + Evidently AI drift replay.
    Triggers retraining only when monitor.py exits 1 (and auto_retrain=True).
    """
    healthy = monitor_champion(
        year=year,
        ref_year=ref_year,
        month=month,
        skip_drift=skip_drift,
        dev=dev,
    )
    if not healthy and auto_retrain:
        cooldown_active, msg = _retrain_cooldown_active()
        if cooldown_active:
            print(f"Skipping scheduled retrain: {msg}")
            return False
        print("Scheduled monitor detected drift/degradation — triggering retrain...")
        _record_retrain(reason="scheduled_monitor_drift")
        train_models(candidate=candidate, features=features, dev=dev)
        promote_champion(dev=dev)
        healthy = monitor_champion(
            year=year,
            ref_year=ref_year,
            month=month,
            skip_drift=skip_drift,
            dev=dev,
            no_retrain=True,
        )
        if not healthy:
            print(
                "Still unhealthy after retrain — rolling back to @previous_champion..."
            )
            if not rollback_champion(target_alias="previous_champion"):
                rollback_champion(target_alias="default_safe")
    return healthy


def _parse_args():
    parser = argparse.ArgumentParser(description="Run or schedule NYC Taxi MLOps flows")
    parser.add_argument(
        "--mode",
        choices=["full", "monitor", "serve-monitor"],
        default="full",
        help="full = train+promote+monitor; monitor = run drift check once; serve-monitor = start scheduled Prefect deployment",
    )
    parser.add_argument("--candidate", type=str, default=None)
    parser.add_argument("--features", type=str, default="no_weather_prophet")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--ref-year", type=int, default=None)
    parser.add_argument("--month", type=int, default=None, choices=range(1, 13))
    parser.add_argument("--skip-drift", action="store_true")
    parser.add_argument(
        "--cron",
        type=str,
        default="0 2 * * *",
        help="Cron schedule for --mode serve-monitor (default: daily at 02:00 UTC)",
    )
    parser.add_argument("--dev", action="store_true")
    parser.add_argument(
        "--no-retrain", action="store_true", help="Skip auto-triggering retraining"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.mode == "monitor":
        monitor_flow(
            year=args.year,
            ref_year=args.ref_year,
            month=args.month,
            skip_drift=args.skip_drift,
            candidate=args.candidate,
            features=args.features,
            dev=args.dev,
            auto_retrain=not args.no_retrain,
        )
    elif args.mode == "serve-monitor":
        print(
            f"Serving scheduled Prefect deployment 'nyc-taxi-monitor-scheduled' (cron='{args.cron}')"
        )
        monitor_flow.serve(
            name="nyc-taxi-monitor-scheduled",
            cron=args.cron,
            parameters={
                "year": args.year,
                "ref_year": args.ref_year,
                "month": args.month,
                "skip_drift": args.skip_drift,
                "candidate": args.candidate,
                "features": args.features,
                "dev": args.dev,
                "auto_retrain": not args.no_retrain,
            },
            tags=["mlops", "monitoring", "evidently"],
        )
    else:
        nyc_taxi_flow(
            candidate=args.candidate,
            features=args.features,
            monitor_year=args.year,
            ref_year=args.ref_year,
            month=args.month,
            skip_drift=args.skip_drift,
            dev=args.dev,
            no_retrain=args.no_retrain,
        )
