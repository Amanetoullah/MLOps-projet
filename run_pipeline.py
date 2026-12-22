"""TP7 - Chaine ML complete et automatisee, de la donnee au service surveille.

    donnees versionnees (DVC) -> preparation -> entrainement -> evaluation
    -> tests automatiques -> enregistrement MLflow -> porte de qualite (F1 >= 0.90)
    -> promotion "champion" -> deploiement Docker Compose -> tests de fumee
    -> verification des metriques Prometheus

Chaque etape s'arrete a la premiere erreur : un modele qui echoue ne peut pas
etre deploye.

Usage (cmd, depuis ml-project, venv active, Docker Desktop demarre) :
    python run_pipeline.py              # chaine complete
    python run_pipeline.py --C 0.5      # avec un autre hyperparametre
    python run_pipeline.py --no-deploy  # sans la partie Docker
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SERVICE = ROOT / "ml-inference-service"
API_URL = "http://localhost:8000"
MLFLOW_URL = "http://localhost:5000"
COMPOSE = ["docker", "compose", "-f", str(SERVICE / "compose.yaml")]

ENV = {**os.environ, "MLFLOW_TRACKING_URI": MLFLOW_URL,
       "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR": "false", "PYTHONIOENCODING": "utf-8"}


def step(number, title, cmd, allow_fail=False):
    print(f"\n{'=' * 70}\n[{number}] {title}\n    $ {' '.join(cmd)}\n{'=' * 70}", flush=True)
    result = subprocess.run(cmd, cwd=ROOT, env=ENV)
    if result.returncode != 0 and not allow_fail:
        raise SystemExit(f"\nECHEC a l'etape [{number}] {title} : chaine arretee.")
    return result.returncode


def wait_for(url, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(3)
    raise SystemExit(f"{url} ne repond pas apres {timeout} s")


def quality_gate():
    """Porte de qualite explicite (cours 10) : F1 < 0.90 -> refus."""
    with open(ROOT / "reports/metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    print(f"Metriques du pipeline DVC : {metrics}")
    if metrics["f1_score"] < 0.90:
        raise ValueError(f"Modele refuse : F1 = {metrics['f1_score']:.3f} < 0.90")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--C", type=float, help="surcharge de train.C pour l'enregistrement")
    parser.add_argument("--no-deploy", action="store_true")
    args = parser.parse_args()
    py = sys.executable
    t0 = time.time()

    step(1, "Pipeline de donnees et d'entrainement (DVC : prepare -> train -> evaluate)",
         ["dvc", "repro"])
    quality_gate()
    step(2, "Tests automatiques (donnees, modele, performance, registre, API)",
         [py, "-m", "pytest", "-q"])

    step(3, "Demarrage du serveur MLflow (Docker Compose)", COMPOSE + ["up", "-d", "mlflow"])
    wait_for(MLFLOW_URL + "/health")

    register = [py, "-m", "registry.train_register"] + (["--C", str(args.C)] if args.C else [])
    step(4, "Entrainement + enregistrement d'une nouvelle version dans le registre", register)
    step(5, "Validation de la version (accuracy et F1 >= 0.90) -> alias candidate",
         [py, "-m", "registry.validate_model"])
    promoted = step(6, "Promotion du candidat -> alias champion (si meilleur ou egal)",
                    [py, "-m", "registry.promote_model"], allow_fail=True) == 0
    if not promoted:
        print("Le champion actuel est conserve (aucune regression deployee).")

    if args.no_deploy:
        print(f"\nChaine terminee sans deploiement en {time.time() - t0:.0f} s.")
        return

    step(7, "Deploiement : construction et (re)demarrage de l'API + Prometheus",
         COMPOSE + ["up", "-d", "--build"])
    if promoted:  # l'API recharge le modele champion au demarrage
        step("7b", "Redemarrage de l'API pour charger le nouveau champion",
             COMPOSE + ["restart", "api"])
    wait_for(API_URL + "/health")

    step(8, "Tests de fumee de l'API deployee (disponibilite, validation, latence)",
         [py, str(SERVICE / "scripts/test_api.py"), API_URL])

    print(f"\n{'=' * 70}\n[9] Verification du monitoring\n{'=' * 70}")
    with urllib.request.urlopen(API_URL + "/metrics") as r:
        lines = [l for l in r.read().decode().splitlines()
                 if l.startswith(("api_requests_total", "model_loaded"))]
    print("\n".join(lines))
    with urllib.request.urlopen(API_URL + "/health") as r:
        print("Service :", json.loads(r.read()))
    print(f"\nChaine complete terminee en {time.time() - t0:.0f} s.")
    print("MLflow : http://localhost:5000 | API : http://localhost:8000/docs | "
          "Prometheus : http://localhost:9090")


if __name__ == "__main__":
    main()
