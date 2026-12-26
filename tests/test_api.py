from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

# Swap to your actual FastAPI app import
from src.mlops_nyc.api import app

client = TestClient(app)


def test_health_ok():
    resp = client.get("/health")
    assert resp.status_code == 200


def test_predict_rejects_invalid_payload():
    resp = client.post("/predict", json={"PULocationID": -5})
    assert resp.status_code == 422


def test_predict_rejects_negative_zone_id():
    payload = {
        "PULocationID": -5,  # only invalid field
        "hour": 14,
        "dow": 2,
        "is_weekend": 0,
        "is_holiday": 0,
        "lag_1": 5.0,
    }
    resp = client.post("/predict", json=payload)

    assert resp.status_code == 422
    assert any("PULocationID" in err["loc"] for err in resp.json()["detail"])


def test_predict_business_rule_non_negative():
    fake_model = MagicMock()
    fake_model.predict.return_value = [-4.0]  # forces negative raw output

    with patch("src.mlops_nyc.api.model", fake_model):
        resp = client.post(
            "/predict",
            json={
                "PULocationID": 132,
                "hour": 14,
                "dow": 2,
                "is_weekend": 0,
                "is_holiday": 0,
                "lag_1": 5.0,
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "prediction" in body
    assert body["prediction"] >= 0
