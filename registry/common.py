"""Configuration partagee par les scripts du Model Registry (TP4).

Toute la configuration vient de variables d'environnement (avec des valeurs par
defaut pour le poste local) : l'adresse du serveur n'est jamais codee en dur.
"""
import os

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT", "Model_Registry_Lab")
MODEL_NAME = os.getenv("MODEL_NAME", "BreastCancerClassifier")

# Seuils de validation (porte de qualite avant production)
MIN_ACCURACY = 0.90
MIN_F1 = 0.90

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"


def load_split(path: str):
    """Retourne (X, y) a partir d'un CSV produit par le pipeline DVC (TP2)."""
    df = pd.read_csv(path)
    return df.drop(columns=["target"]), df["target"]


def evaluate(model, X, y) -> dict:
    y_pred = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "f1_score": float(f1_score(y, y_pred)),
    }


def passes_thresholds(metrics: dict) -> bool:
    """Regle de validation : les deux seuils doivent etre atteints."""
    return metrics["accuracy"] >= MIN_ACCURACY and metrics["f1_score"] >= MIN_F1
