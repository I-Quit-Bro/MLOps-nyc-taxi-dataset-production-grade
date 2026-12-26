import subprocess
import sys


def test_pipeline_cli_help():
    result = subprocess.run(
        [sys.executable, "pipeline.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    for expected in ("full", "monitor", "serve-monitor", "--cron", "--no-retrain"):
        assert expected in result.stdout
