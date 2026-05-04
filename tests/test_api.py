import os
import pytest
import sys
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "app"))
from app.api import app


@pytest.fixture
def client():
    app.config["TESTING"] = True

    with app.test_client() as client:
        yield client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "healthy"
    assert data["model_version"] == "v1"


def test_predict_success(client):
    payload = {
        "LIMIT_BAL": 20000,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 24,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": -1,
        "PAY_4": -1,
        "PAY_5": -2,
        "PAY_6": -2,
        "BILL_AMT1": 3913,
        "BILL_AMT2": 3102,
        "BILL_AMT3": 689,
        "BILL_AMT4": 0,
        "BILL_AMT5": 0,
        "BILL_AMT6": 0,
        "PAY_AMT1": 0,
        "PAY_AMT2": 689,
        "PAY_AMT3": 0,
        "PAY_AMT4": 0,
        "PAY_AMT5": 0,
        "PAY_AMT6": 0
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.get_json()

    assert "prediction" in data
    assert "probability" in data
    assert "model_version" in data

    assert data["prediction"] in [0, 1]
    assert 0 <= data["probability"] <= 1
    assert data["model_version"] == "v1"


def test_predict_missing_feature(client):
    payload = {
        "LIMIT_BAL": 20000
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 400

    data = response.get_json()

    assert "error" in data
    assert "Missing required features" in data["error"]
