from pathlib import Path
import subprocess
import sys

PIPELINE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "mlops_nyc"
    / "nyc_taxi_flow"
    / "pipeline.py"
)


def test_pipeline_cli_help():
    result = subprocess.run(
        [sys.executable, str(PIPELINE_PATH), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    for expected in ("full", "monitor", "serve-monitor", "--cron", "--no-retrain"):
        assert expected in result.stdout
