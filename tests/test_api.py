"""Tests de l'API d'inference (TP5/TP6) sans serveur MLflow ni Docker.

Le chargement depuis MLflow est remplace par le modele produit par DVC
(fixture `model`) : on teste le contrat HTTP de l'API, et ces tests tournent
aussi dans la CI GitHub Actions.
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml-inference-service"))
from app import main  # noqa: E402

SAMPLE = [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419,
          0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373,
          0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622,
          0.6656, 0.7119, 0.2654, 0.4601, 0.1189]


@pytest.fixture
def client(model, monkeypatch):
    def fake_load():
        main.state.update(model=model, version="test")
        return True
    monkeypatch.setattr(main, "load_model", fake_load)
    with TestClient(main.app) as c:
        yield c
    main.state.update(model=None, version=None)


@pytest.fixture
def client_without_model(monkeypatch):
    monkeypatch.setattr(main, "load_model", lambda: False)
    main.state.update(model=None, version=None, last_attempt=0.0)
    with TestClient(main.app) as c:
        yield c


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_predict_valid_input(client):
    r = client.post("/predict", json={"features": SAMPLE})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] == 0 and body["label"] == "malignant"
    assert 0.5 <= body["probability"] <= 1.0


@pytest.mark.parametrize("payload", [
    {"features": SAMPLE[:29]},          # trop court
    {"features": SAMPLE + [1.0]},       # trop long
    {"features": ["abc"] * 30},         # mauvais type
    {},                                 # champ manquant
])
def test_predict_invalid_input_returns_422(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_model_unavailable_returns_503(client_without_model):
    assert client_without_model.get("/health").status_code == 503
    assert client_without_model.post("/predict", json={"features": SAMPLE}).status_code == 503


def test_metrics_endpoint_counts_requests(client):
    client.post("/predict", json={"features": SAMPLE})
    text = client.get("/metrics").text
    assert "api_requests_total" in text
    assert "api_request_duration_seconds" in text
    assert 'model_predictions_total{label="malignant"}' in text
