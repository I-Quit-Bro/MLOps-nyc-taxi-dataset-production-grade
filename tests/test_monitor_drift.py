import json
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

FLOW_DIR = Path(__file__).resolve().parents[1] / "src" / "mlops_nyc" / "nyc_taxi_flow"
if str(FLOW_DIR) not in sys.path:
    sys.path.insert(0, str(FLOW_DIR))

import monitor  # noqa: E402


# --- _parse_ref_years ---


def test_parse_ref_years_filters_future_and_current():
    assert monitor._parse_ref_years("2022, 2023, 2024, 2025, 2026", 2025) == [
        2022,
        2023,
        2024,
    ]
    assert monitor._parse_ref_years([2022, 2025], 2025) == [2022]
    assert monitor._parse_ref_years(None, 2025) == [2024]


# --- _find_feature_root ---


def test_find_feature_root_prefers_fe_over_pfe(tmp_path: Path):
    fe = tmp_path / "fe_all"
    pfe = tmp_path / "fe_prophet"
    (fe / "2024").mkdir(parents=True)
    (pfe / "test_2024").mkdir(parents=True)
    (fe / "2024" / "2024-01.parquet").write_bytes(b"")
    (pfe / "test_2024" / "part.parquet").write_bytes(b"")

    paths = {
        "FE": fe,
        "ENR": tmp_path / "enr",
        "HOL": tmp_path / "hol",
        "ZON": tmp_path / "zon",
        "DEM": tmp_path / "dem",
        "PFE": pfe,
    }
    assert monitor._find_feature_root(paths) == fe


def test_find_feature_root_raises_when_empty(tmp_path: Path):
    paths = {k: tmp_path / k.lower() for k in ("FE", "ENR", "HOL", "ZON", "DEM", "PFE")}
    with pytest.raises(FileNotFoundError):
        monitor._find_feature_root(paths)


# --- _select_drift_columns ---


def test_select_drift_columns_skips_constant_and_non_numeric():
    ref = pd.DataFrame(
        {
            "pickups": [1.0, 2.0, 3.0],
            "lag_1": [2.0, 3.0, 4.0],
            "const_col": [5, 5, 5],
            "text_col": ["a", "b", "c"],
        }
    )
    cur = pd.DataFrame(
        {
            "pickups": [1.0, 4.0, 3.0],
            "lag_1": [2.0, 5.0, 4.0],
            "const_col": [5, 5, 5],
            "text_col": ["a", "b", "c"],
        }
    )
    cfg = {"pipeline": {"default_features": "no_weather_prophet"}}
    with patch.dict(
        monitor.FEAT_MAP, {"no_weather_prophet": ["lag_1", "const_col", "text_col"]}
    ):
        cols = monitor._select_drift_columns(ref, cur, cfg)

    assert "pickups" in cols
    assert "lag_1" in cols
    assert "const_col" not in cols
    assert "text_col" not in cols


# --- _extract_drift_summary ---


def test_extract_drift_summary_v07_format():
    report_dict = {
        "metrics": [
            {
                "metric_name": "DriftedColumnsCount",
                "value": {"count": 1, "share": 0.25},
            },
            {
                "metric_name": "ValueDrift(column=week_cos1,method=wasserstein)",
                "config": {
                    "column": "week_cos1",
                    "method": "wasserstein",
                    "threshold": 0.1,
                },
                "value": 0.15,
            },
            {
                "metric_name": "ValueDrift(column=pickups,method=ks)",
                "config": {"column": "pickups", "method": "ks", "threshold": 0.05},
                "value": 0.42,  # p-value >= 0.05 -> NOT drifted
            },
        ]
    }
    summary = monitor._extract_drift_summary(report_dict, total_cols=4)
    assert summary["drifted_columns"] == 1
    assert summary["drift_share"] == 0.25
    assert summary["drifted_feature_names"] == ["week_cos1"]


def test_extract_drift_summary_legacy_format():
    report_dict = {
        "metrics": [
            {
                "result": {
                    "share_of_drifted_columns": 0.5,
                    "number_of_drifted_columns": 1,
                    "drift_by_columns": {
                        "pickups": {"drift_detected": True},
                        "hour": {"drift_detected": False},
                    },
                }
            }
        ]
    }
    summary = monitor._extract_drift_summary(report_dict, total_cols=2)
    assert summary["drifted_columns"] == 1
    assert summary["drift_share"] == 0.5
    assert summary["drifted_feature_names"] == ["pickups"]


# --- check_health ---


def test_check_health_vs_naive_baseline(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    meta_path = models_dir / "champion.json"

    fake_paths = {"MODELS": models_dir}

    with patch.object(monitor, "get_paths", return_value=fake_paths):
        # Missing champion.json -> False
        assert monitor.check_health(2025, cfg={}) is False

        # Better than naive -> True
        meta_path.write_text(json.dumps({"holdout_wape": 24.5, "naive_15m_wape": 29.2}))
        assert monitor.check_health(2025, cfg={}) is True

        # Worse than naive -> False
        meta_path.write_text(json.dumps({"holdout_wape": 31.0, "naive_15m_wape": 29.2}))
        assert monitor.check_health(2025, cfg={}) is False

        # No naive baseline -> falls back to wape_alert_pct
        meta_path.write_text(json.dumps({"holdout_wape": 26.0}))
        assert (
            monitor.check_health(2025, cfg={"monitor": {"wape_alert_pct": 28.0}})
            is True
        )
        assert (
            monitor.check_health(2025, cfg={"monitor": {"wape_alert_pct": 25.0}})
            is False
        )
