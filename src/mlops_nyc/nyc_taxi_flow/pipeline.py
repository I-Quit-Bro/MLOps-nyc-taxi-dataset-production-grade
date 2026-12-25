import argparse
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(dotenv_path=HERE / ".env" if (HERE / ".env").exists() else None)

from prefect import flow, task


def _run_cmd(cmd: list[str], check: bool = True) -> int:
    print(f"Running: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=HERE, check=check)
    return res.returncode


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
    year: int = 2025, dev: bool = False, no_retrain: bool = False
) -> bool:
    cmd = [sys.executable, str(HERE / "monitor.py"), "--year", str(year)]
    if dev:
        cmd.append("--dev")
    if no_retrain:
        cmd.append("--no-retrain")
    code = _run_cmd(cmd, check=False)
    return code == 0  # True = healthy, False = degradation alert


@task
def rollback_champion(target_alias: str = "previous_champion") -> bool:
    from promote import rollback_champion as _rollback

    return _rollback(target_alias=target_alias)


@flow(name="nyc-taxi-mlops")
def nyc_taxi_flow(
    candidate: str | None = None,
    features: str = "no_weather_prophet",
    monitor_year: int = 2025,
    dev: bool = False,
    no_retrain: bool = False,
):
    build_features()
    train_models(candidate=candidate, features=features, dev=dev)
    promote_champion(dev=dev)
    healthy = monitor_champion(year=monitor_year, dev=dev, no_retrain=no_retrain)
    if not healthy and not no_retrain:
        print("Monitor alerted degradation — retraining...")
        train_models(
            candidate=candidate,
            features=features,
            dev=dev,
        )
        promote_champion(dev=dev)
        if not monitor_champion(year=monitor_year, dev=dev, no_retrain=True):
            print("Still unhealthy after retrain — rolling back to @previous_champion...")
            if not rollback_champion(target_alias="previous_champion"):
                print("@previous_champion failed — falling back to @default_safe...")
                rollback_champion(target_alias="default_safe")


def _parse_args():
    parser = argparse.ArgumentParser(description="Run NYC Taxi MLOps flow")
    parser.add_argument("--candidate", type=str, default=None)
    parser.add_argument("--features", type=str, default="no_weather_prophet")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument(
        "--no-retrain", action="store_true", help="Skip auto-triggering retraining"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    nyc_taxi_flow(
        candidate=args.candidate,
        features=args.features,
        monitor_year=args.year,
        dev=args.dev,
        no_retrain=args.no_retrain,
    )
