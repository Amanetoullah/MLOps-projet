"""Entraînement du modèle de référence avec suivi MLflow.

Usage (depuis la racine du projet) : python -m src.train
"""
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import load_data, split_data


def main():
    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(
        df, cfg["data"]["test_size"], cfg["data"]["random_state"]
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=cfg["model"]["C"],
            max_iter=cfg["model"]["max_iter"],
            random_state=cfg["data"]["random_state"],
        )),
    ])

    with mlflow.start_run():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1_score": f1_score(y_test, pred),
        }

        # 1. Paramètres
        mlflow.log_params({
            "model_type": "LogisticRegression",
            "C": cfg["model"]["C"],
            "max_iter": cfg["model"]["max_iter"],
            "test_size": cfg["data"]["test_size"],
            "random_state": cfg["data"]["random_state"],
        })
        # 2. Métriques
        mlflow.log_metrics(metrics)

        # 3. Artefacts : modèle, métriques, configuration
        Path("models").mkdir(exist_ok=True)
        Path("reports").mkdir(exist_ok=True)
        joblib.dump(model, "models/model.joblib")
        with open("reports/metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4)

        mlflow.log_artifact("reports/metrics.json")
        mlflow.log_artifact("config.yaml")
        mlflow.sklearn.log_model(model, "model")

        print("Métriques :", metrics)


if __name__ == "__main__":
    main()
