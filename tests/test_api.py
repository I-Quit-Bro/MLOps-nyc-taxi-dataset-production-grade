from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from src.mlops_nyc.serving import api as api_mod

client = TestClient(api_mod.app)


def test_health_no_model_loaded(monkeypatch):
    monkeypatch.setattr(api_mod.service, "model", None)
    monkeypatch.setattr(api_mod.service, "meta", None)
    monkeypatch.setattr(api_mod.service, "source", "none")

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "no_model_loaded"
    assert body["champion"] is None


def test_health_with_champion_loaded(monkeypatch):
    monkeypatch.setattr(api_mod.service, "model", object())
    monkeypatch.setattr(api_mod.service, "source", "local:champion.txt")
    monkeypatch.setattr(
        api_mod.service,
        "meta",
        {
            "run": "lgb_v1",
            "flavor": "lgb",
            "features": ["PULocationID", "lag_1"],
            "holdout_wape": 24.5,
            "naive_15m_wape": 29.2,
        },
    )

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["champion"]["run"] == "lgb_v1"
    assert body["champion"]["n_features"] == 2
    assert body["champion"]["holdout_wape"] == 24.5


def test_predict_rejects_empty_records():
    resp = client.post("/predict", json={"records": []})
    assert resp.status_code == 422
    assert any("records" in err["loc"] for err in resp.json()["detail"])


def test_predict_rejects_missing_required_features(monkeypatch):
    monkeypatch.setattr(api_mod.service, "model", MagicMock())
    monkeypatch.setattr(
        api_mod.service,
        "meta",
        {
            "run": "lgb_v1",
            "flavor": "lgb",
            "features": ["PULocationID", "lag_1", "hour"],
        },
    )

    resp = client.post(
        "/predict", json={"records": [{"PULocationID": 132, "hour": 14}]}
    )
    assert resp.status_code == 422
    assert "lag_1" in resp.json()["detail"]


def test_predict_clips_negatives_rounds_and_preserves_feature_order(monkeypatch):
    fake_bst = MagicMock()
    captured_X = {}

    def _fake_predict(X):
        captured_X["arr"] = X
        return np.array([-4.0, 12.3456])

    fake_bst.predict.side_effect = _fake_predict

    monkeypatch.setattr(api_mod.service, "model", fake_bst)
    monkeypatch.setattr(api_mod.service, "source", "local:test.txt")
    monkeypatch.setattr(
        api_mod.service,
        "meta",
        {
            "run": "lgb_test",
            "flavor": "lgb",
            "features": ["PULocationID", "lag_1", "hour"],
        },
    )

    # Send keys in a different order than meta["features"] to verify reordering
    payload = {
        "records": [
            {"hour": 14, "lag_1": 5.0, "PULocationID": 132},
            {"lag_1": 9.0, "hour": 20, "PULocationID": 161},
        ]
    }
    resp = client.post("/predict", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "lgb_test"
    assert body["flavor"] == "lgb"
    assert body["predictions"] == [
        0.0,
        12.346,
    ]  # clipped >= 0 and rounded to 3 decimals

    # Verify exact column order passed to the booster: [PULocationID, lag_1, hour]
    expected_X = np.array([[132.0, 5.0, 14.0], [161.0, 9.0, 20.0]], dtype=np.float32)
    np.testing.assert_array_equal(captured_X["arr"], expected_X)


def test_predict_returns_503_when_model_fails(monkeypatch):
    monkeypatch.setattr(
        api_mod.service,
        "predict_records",
        MagicMock(side_effect=RuntimeError("registry unavailable")),
    )
    resp = client.post("/predict", json={"records": [{"PULocationID": 132}]})
    assert resp.status_code == 503
    assert "registry unavailable" in resp.json()["detail"]


def test_predict_zone_rejects_out_of_range_zone():
    resp = client.get("/predict/zone", params={"zone": 0, "year": 2025, "month": 1})
    assert resp.status_code == 422
    assert any("zone" in err["loc"] for err in resp.json()["detail"])

    resp = client.get("/predict/zone", params={"zone": 264, "year": 2025, "month": 1})
    assert resp.status_code == 422
    assert any("zone" in err["loc"] for err in resp.json()["detail"])


def test_predict_zone_returns_404_when_data_missing(monkeypatch):
    monkeypatch.setattr(
        api_mod.service,
        "predict_zone_history",
        MagicMock(side_effect=FileNotFoundError("Feature file not found for 2099-01")),
    )
    resp = client.get("/predict/zone", params={"zone": 161, "year": 2099, "month": 1})
    assert resp.status_code == 404
    assert "2099-01" in resp.json()["detail"]
