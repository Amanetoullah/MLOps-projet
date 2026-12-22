"""TP4 - Etape 1 : entrainer, journaliser et ENREGISTRER le modele.

Chaque execution cree un run MLflow et une NOUVELLE VERSION du modele
"BreastCancerClassifier" dans le Model Registry.

Usage :
    python -m registry.train_register            # hyperparametres de params.yaml
    python -m registry.train_register --C 0.1    # surcharge d'un hyperparametre
"""
import argparse

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import skops
import sklearn
import yaml
from mlflow.models import infer_signature

from registry.common import (EXPERIMENT_NAME, MODEL_NAME, TEST_PATH,
                             TRACKING_URI, TRAIN_PATH, evaluate, load_split)
from src.evaluate import git_commit
from src.train import build_model


def parse_args():
    with open("params.yaml", encoding="utf-8") as f:
        p = yaml.safe_load(f)["train"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--C", type=float, default=p["C"])
    parser.add_argument("--max-iter", type=int, default=p["max_iter"])
    parser.add_argument("--random-state", type=int, default=p["random_state"])
    return parser.parse_args()


def main():
    args = parse_args()
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, y_train = load_split(TRAIN_PATH)
    X_test, y_test = load_split(TEST_PATH)

    model = build_model(args.C, args.max_iter, args.random_state)
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)

    with mlflow.start_run() as run:
        mlflow.set_tag("git_commit", git_commit())
        mlflow.log_params({"C": args.C, "max_iter": args.max_iter,
                           "random_state": args.random_state})
        mlflow.log_metrics(metrics)
        # La signature decrit le schema d'entree/sortie du modele
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=infer_signature(X_test, model.predict(X_test)),
            input_example=X_test.head(2),
            # Dependances declarees explicitement (versions figees) :
            # l'environnement de service (API, Docker) pourra etre reconstruit
            pip_requirements=[
                f"mlflow=={mlflow.__version__}",
                f"scikit-learn=={sklearn.__version__}",
                f"skops=={skops.__version__}",   # format de serialisation securise
                f"pandas=={pd.__version__}",
                f"numpy=={np.__version__}",
            ],
        )

    # Enregistrement : nouvelle version sous le meme nom logique
    mv = mlflow.register_model(info.model_uri, MODEL_NAME)
    print(f"Run {run.info.run_id} | C={args.C} | {metrics}")
    print(f"Modele enregistre : {MODEL_NAME} version {mv.version}")


if __name__ == "__main__":
    main()
