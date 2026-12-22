"""TP5 - Tests fonctionnels et mesure de latence de l'API (bibliotheque standard).

Usage : python scripts/test_api.py [URL]   (defaut http://localhost:8000)
Resultats affiches et enregistres dans results/api_tests.json
"""
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"

# Premier exemple du jeu Breast Cancer (tumeur maligne, classe 0)
SAMPLE = [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419,
          0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373,
          0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622,
          0.6656, 0.7119, 0.2654, 0.4601, 0.1189]


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(URL + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


CASES = [  # (nom, methode, chemin, corps, code HTTP attendu)
    ("Health check", "GET", "/health", None, 200),
    ("Requete valide", "POST", "/predict", {"features": SAMPLE}, 200),
    ("Liste trop courte (29 valeurs)", "POST", "/predict", {"features": SAMPLE[:29]}, 422),
    ("Liste trop longue (31 valeurs)", "POST", "/predict", {"features": SAMPLE + [1.0]}, 422),
    ("Type incorrect (texte)", "POST", "/predict", {"features": ["abc"] * 30}, 422),
    ("Champ manquant", "POST", "/predict", {}, 422),
]


def main():
    results = {"url": URL, "tests": [], "latency_ms": {}}
    print(f"Tests de {URL}\n")
    for name, method, path, body, expected in CASES:
        status, payload = call(method, path, body)
        ok = status == expected
        results["tests"].append({"test": name, "attendu": expected, "obtenu": status,
                                 "ok": ok, "reponse": payload})
        print(f"[{'OK ' if ok else 'ECHEC'}] {name:<32} attendu {expected}, obtenu {status}")
        if path == "/predict" and status == 200:
            print(f"        -> {payload}")

    # Latence : L = t_reponse - t_requete, sur 100 requetes /predict
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        call("POST", "/predict", {"features": SAMPLE})
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    lat = {"n": len(times), "moyenne": statistics.mean(times),
           "mediane": statistics.median(times),
           "p95": times[int(0.95 * len(times)) - 1], "p99": times[int(0.99 * len(times)) - 1],
           "debit_req_par_s": 1000 / statistics.mean(times)}
    results["latency_ms"] = {k: round(v, 2) for k, v in lat.items()}
    print("\nLatence /predict (ms) :", results["latency_ms"])

    out = Path(__file__).resolve().parents[1] / "results" / "api_tests.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResultats enregistres dans {out}")
    sys.exit(0 if all(t["ok"] for t in results["tests"]) else 1)


if __name__ == "__main__":
    main()
