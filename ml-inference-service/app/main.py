"""API d'inference FastAPI pour le modele BreastCancerClassifier.

TP5 : le modele n'est PAS copie dans l'image ; il est telecharge au demarrage
depuis le MLflow Model Registry, par son alias
(models:/BreastCancerClassifier@champion). Promouvoir une autre version (TP4)
puis redemarrer l'API suffit a la deployer.

TP6 : instrumentation (logs structures JSON + metriques Prometheus sur /metrics).
"""
import json
import logging
import os
import time
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from mlflow import MlflowClient
from prometheus_client import (CONTENT_TYPE_LATEST, Counter, Gauge, Histogram,
                               generate_latest)
from pydantic import BaseModel, Field

# Configuration externalisee (variables d'environnement, voir .env.example)
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "BreastCancerClassifier")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
N_FEATURES = 30


# --- TP6 : logs structures (une ligne JSON par evenement, facile a filtrer) ---
class JsonFormatter(logging.Formatter):
    def format(self, record):
        entry = {"time": self.formatTime(record), "level": record.levelname,
                 "logger": record.name, "message": record.getMessage()}
        entry.update(getattr(record, "extra_fields", {}))
        return json.dumps(entry, ensure_ascii=False)


_handler = logging.StreamHandler()
_handler.setFormatter(JsonFormatter())
logger = logging.getLogger("inference-api")
logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

# --- TP6 : metriques Prometheus ---
REQUESTS = Counter("api_requests_total", "Nombre total de requetes HTTP",
                   ["method", "endpoint", "status"])
LATENCY = Histogram("api_request_duration_seconds", "Duree de traitement des requetes",
                    ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
PREDICTIONS = Counter("model_predictions_total", "Predictions par classe", ["label"])
CONFIDENCE = Histogram("model_prediction_confidence", "Probabilite de la classe predite",
                       buckets=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0))
MODEL_LOADED = Gauge("model_loaded", "1 si le modele est charge, 0 sinon")

# Echec rapide si MLflow est injoignable (pas de longues tentatives bloquantes)
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
mlflow.set_tracking_uri(TRACKING_URI)
state = {"model": None, "version": None, "last_attempt": 0.0}
RETRY_DELAY_S = 10


def load_model() -> bool:
    """Charge le modele depuis le registre. Retourne False si indisponible."""
    uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    state["last_attempt"] = time.monotonic()
    try:
        # Flavor sklearn (et non pyfunc) pour disposer de predict_proba
        state["model"] = mlflow.sklearn.load_model(uri)
        state["version"] = MlflowClient().get_model_version_by_alias(
            MODEL_NAME, MODEL_ALIAS).version
        MODEL_LOADED.set(1)
        logger.info("Modele charge : %s (version %s)", uri, state["version"])
        return True
    except Exception as exc:  # serveur MLflow absent, alias inexistant...
        MODEL_LOADED.set(0)
        logger.error("Echec du chargement de %s : %s", uri, exc)
        return False


def get_model():
    """Le modele, ou une erreur 503 controlee s'il reste indisponible.

    Nouvelle tentative au plus toutes les 10 s : l'API se retablit seule si
    MLflow demarre apres elle.
    """
    if state["model"] is None:
        if time.monotonic() - state["last_attempt"] < RETRY_DELAY_S or not load_model():
            raise HTTPException(status_code=503, detail="Model not loaded")
    return state["model"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()  # au demarrage ; l'API demarre meme si MLflow est absent
    yield


app = FastAPI(title="Breast Cancer Inference API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    """TP6 : pour chaque requete -> compteur, latence et une ligne de log JSON."""
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        duration = time.perf_counter() - start
        path = request.url.path
        if path != "/metrics":  # ne pas mesurer la collecte elle-meme
            REQUESTS.labels(request.method, path, str(status)).inc()
            LATENCY.labels(path).observe(duration)
            logger.info("request", extra={"extra_fields": {
                "method": request.method, "path": path, "status": status,
                "latency_ms": round(duration * 1000, 2)}})


@app.get("/metrics", include_in_schema=False)
def metrics():
    """Endpoint lu par Prometheus toutes les 5 secondes."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


class PredictionRequest(BaseModel):
    # Validation automatique : exactement 30 nombres, sinon HTTP 422
    features: list[float] = Field(..., min_length=N_FEATURES, max_length=N_FEATURES)


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probability: float
    model_version: str


@app.get("/health")
def health():
    get_model()
    return {"status": "healthy", "model": MODEL_NAME, "alias": MODEL_ALIAS,
            "version": state["version"]}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    model = get_model()
    try:
        # Memes noms de colonnes qu'a l'entrainement
        X = pd.DataFrame([request.features], columns=model.feature_names_in_)
        prediction = int(model.predict(X)[0])
        probability = float(model.predict_proba(X)[0].max())
    except Exception as exc:
        logger.exception("Erreur de prediction")
        raise HTTPException(status_code=500, detail=str(exc))
    label = "malignant" if prediction == 0 else "benign"  # 0 = malin (sklearn)
    PREDICTIONS.labels(label).inc()     # distribution des sorties (derive des predictions)
    CONFIDENCE.observe(probability)     # une confiance qui baisse peut signaler une derive
    return PredictionResponse(
        prediction=prediction,
        label=label,
        probability=probability,
        model_version=str(state["version"]),
    )
