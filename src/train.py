"""Etape 2 du pipeline : entrainement du modele.

Entrees : data/processed/train.csv + params.yaml (section train)
Sortie  : models/model.joblib
"""
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path("models/model.joblib")


def build_model(C: float, max_iter: int, random_state: int) -> Pipeline:
    """Normalisation + regression logistique (le scaler est ajuste sur train seulement)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=C, max_iter=max_iter, random_state=random_state
        )),
    ])


def main():
    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)["train"]

    df = pd.read_csv("data/processed/train.csv")
    X = df.drop(columns=["target"])
    y = df["target"]

    model = build_model(params["C"], params["max_iter"], params["random_state"])
    model.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Entrainement termine (C={params['C']}) : modele sauvegarde dans {MODEL_PATH}.")


if __name__ == "__main__":
    main()
