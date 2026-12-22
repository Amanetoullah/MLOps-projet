"""TP4 - Etape 3 : PROMOUVOIR le candidat en "champion".

Regles :
  1. seule une version portant l'alias candidate ET validee peut etre promue ;
  2. elle doit etre au moins aussi bonne (F1) que le champion actuel ;
  3. l'ancien champion est note dans un tag (retour arriere possible).
Ensuite le modele est charge par son alias, comme le fera l'API (TP5).
"""
import sys

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from registry.common import MODEL_NAME, TEST_PATH, TRACKING_URI, load_split


def get_by_alias(client, alias):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except MlflowException:
        return None


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    candidate = get_by_alias(client, "candidate")
    if candidate is None or candidate.tags.get("validation_status") != "passed":
        sys.exit("Aucun candidat valide : lancer validate_model d'abord.")

    champion = get_by_alias(client, "champion")
    if champion is not None and champion.version != candidate.version:
        cand_f1 = float(candidate.tags["val_f1_score"])
        champ_f1 = float(champion.tags.get("val_f1_score", 0))
        if cand_f1 < champ_f1:
            sys.exit(f"Promotion refusee : F1 candidat {cand_f1} < champion {champ_f1}")
        client.set_model_version_tag(MODEL_NAME, candidate.version,
                                     "previous_champion", champion.version)

    client.set_registered_model_alias(MODEL_NAME, "champion", candidate.version)
    print(f"Version {candidate.version} promue -> alias 'champion'")

    # Verification : chargement par alias (nom logique, sans numero de version)
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
    X_test, _ = load_split(TEST_PATH)
    print("Predictions du champion sur 5 exemples :", model.predict(X_test.head(5)).tolist())


if __name__ == "__main__":
    main()
