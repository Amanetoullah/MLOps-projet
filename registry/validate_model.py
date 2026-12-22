"""TP4 - Etape 2 : VALIDER une version et lui donner l'alias "candidate".

Le modele est recharge depuis le registre puis reevalue sur le jeu de test :
on valide l'artefact reellement stocke, pas les chiffres annonces par le run.

Usage :
    python -m registry.validate_model              # derniere version
    python -m registry.validate_model --version 2  # version precise
"""
import argparse
import sys

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from registry.common import (MIN_ACCURACY, MIN_F1, MODEL_NAME, TEST_PATH,
                             TRACKING_URI, evaluate, load_split,
                             passes_thresholds)


def latest_version(client: MlflowClient) -> str:
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        sys.exit(f"Aucune version de {MODEL_NAME} : lancer train_register d'abord.")
    return str(max(int(v.version) for v in versions))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version")
    args = parser.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    version = args.version or latest_version(client)

    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
    X_test, y_test = load_split(TEST_PATH)
    metrics = evaluate(model, X_test, y_test)

    # Les resultats de validation sont stockes sur la version (tracabilite)
    for k, v in metrics.items():
        client.set_model_version_tag(MODEL_NAME, version, f"val_{k}", f"{v:.4f}")

    if passes_thresholds(metrics):
        client.set_model_version_tag(MODEL_NAME, version, "validation_status", "passed")
        client.set_registered_model_alias(MODEL_NAME, "candidate", version)
        print(f"Version {version} VALIDEE {metrics} -> alias 'candidate'")
    else:
        client.set_model_version_tag(MODEL_NAME, version, "validation_status", "rejected")
        print(f"Version {version} REJETEE {metrics} "
              f"(seuils : accuracy >= {MIN_ACCURACY}, f1 >= {MIN_F1})")
        sys.exit(1)


if __name__ == "__main__":
    main()
