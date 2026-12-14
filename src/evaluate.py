"""Etape 3 du pipeline : evaluation du modele et suivi MLflow.

Entrees : models/model.joblib + data/processed/test.csv + params.yaml
Sorties : reports/metrics.json + un run MLflow (parametres, metriques, modele)
"""
import json
import subprocess
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

METRICS_PATH = Path("reports/metrics.json")


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1_score": float(f1_score(y_true, y_pred)),
    }


def git_commit() -> str:
    """Commit Git courant, pour relier le run MLflow a la version du code."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def main():
    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    test = pd.read_csv("data/processed/test.csv")
    X_test = test.drop(columns=["target"])
    y_test = test["target"]

    model = joblib.load("models/model.joblib")
    metrics = compute_metrics(y_test, model.predict(X_test))

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    # Tracabilite : chaque execution de l'evaluation devient un run MLflow
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])
    with mlflow.start_run():
        mlflow.set_tag("git_commit", git_commit())
        mlflow.log_params({f"prepare.{k}": v for k, v in params["prepare"].items()})
        mlflow.log_params({f"train.{k}": v for k, v in params["train"].items()})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(METRICS_PATH))
        mlflow.log_artifact("params.yaml")
        mlflow.sklearn.log_model(model, "model")

    print("Metriques :", metrics)


if __name__ == "__main__":
    main()
