"""TP6 - Envoie du trafic a l'API pour alimenter les metriques Prometheus.

  phase 1 : lot "stable"  (meme distribution que l'entrainement)
  phase 2 : lot "derive"  (donnees simulees par drift_detection.py)
  + quelques requetes invalides (HTTP 422) pour le taux d'erreur.

Usage : python ml-inference-service/monitoring/send_traffic.py [URL]
(lancer d'abord drift_detection.py qui cree monitoring/data/)
"""
import csv
import json
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
DATA = Path(__file__).resolve().parent / "data"


def predict(features):
    req = urllib.request.Request(URL + "/predict", method="POST",
                                 data=json.dumps({"features": features}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, None


def run_batch(name):
    with open(DATA / f"production_{name}.csv", encoding="utf-8") as f:
        rows = [[float(v) for v in row.values()] for row in csv.DictReader(f)]
    labels, low_conf = Counter(), 0
    for features in rows:
        status, body = predict(features)
        if status == 200:
            labels[body["label"]] += 1
            low_conf += body["probability"] < 0.9
    n = sum(labels.values())
    print(f"Lot {name:<7}: {n} predictions, {dict(labels)}, "
          f"maligne = {labels['malignant'] / n:.1%}, confiance < 0.9 = {low_conf / n:.1%}")


if __name__ == "__main__":
    run_batch("stable")
    run_batch("derive")
    errors = sum(predict([1.0] * 10)[0] == 422 for _ in range(5))
    print(f"Requetes invalides envoyees : 5 (HTTP 422 recus : {errors})")
