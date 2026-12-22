"""TP6 - Simulation et detection d'une derive des donnees (data drift).

Reference  : donnees d'entrainement (distribution connue du modele).
Production : deux lots simules a partir du jeu de test
  - "stable" : jeu de test inchange (meme distribution) -> pas de derive attendue ;
  - "derive" : changement d'appareil d'imagerie simule -> les mesures de taille
    (radius, perimeter, area) sont surestimees de 25 % et la texture est bruitee.

Pour chaque variable : test de Kolmogorov-Smirnov (ks_2samp, derive si p < 0,05)
et PSI (Population Stability Index). Comme les labels du jeu de test sont connus,
on mesure aussi l'IMPACT reel sur le modele (accuracy, F1) : une derive
statistique n'implique pas forcement une baisse de performance.

Usage (depuis ml-project, venv active) :
    python ml-inference-service/monitoring/drift_detection.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]          # ml-project/
OUT = Path(__file__).resolve().parent / "data"
RESULTS = Path(__file__).resolve().parents[1] / "results"
P_VALUE_THRESHOLD = 0.05
DRIFT_SHARE_ALERT = 0.30   # alerte si plus de 30 % des variables derivent


def simulate_drift(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drifted = df.copy()
    size_cols = [c for c in df.columns if any(k in c for k in ("radius", "perimeter", "area"))]
    drifted[size_cols] = drifted[size_cols] * 1.25
    texture_cols = [c for c in df.columns if "texture" in c]
    drifted[texture_cols] = drifted[texture_cols] + rng.normal(
        0, df[texture_cols].std().values, size=(len(df), len(texture_cols)))
    return drifted


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI = somme (P_i - Q_i) * ln(P_i / Q_i) sur des intervalles de la reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(reference, edges)[0] / len(reference)
    q = np.histogram(current, edges)[0] / len(current)
    p, q = np.clip(p, 1e-6, None), np.clip(q, 1e-6, None)
    return float(np.sum((p - q) * np.log(p / q)))


def compare(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in reference.columns:
        stat, p_value = ks_2samp(reference[col], current[col])
        rows.append({"variable": col,
                     "moy_reference": reference[col].mean(),
                     "moy_production": current[col].mean(),
                     "ks_statistic": stat, "p_value": p_value,
                     "psi": psi(reference[col], current[col]),
                     "derive": bool(p_value < P_VALUE_THRESHOLD)})
    return pd.DataFrame(rows)


def main():
    train = pd.read_csv(ROOT / "data/processed/train.csv")
    test = pd.read_csv(ROOT / "data/processed/test.csv")
    model = joblib.load(ROOT / "models/model.joblib")

    reference = train.drop(columns=["target"])
    batches = {"stable": test.drop(columns=["target"]),
               "derive": simulate_drift(test.drop(columns=["target"]))}

    OUT.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    reference.to_csv(OUT / "reference.csv", index=False)

    summary = {}
    for name, batch in batches.items():
        batch.to_csv(OUT / f"production_{name}.csv", index=False)
        report = compare(reference, batch)
        report.to_csv(RESULTS / f"drift_report_{name}.csv", index=False)
        y_pred = model.predict(batch)
        share = report["derive"].mean()
        summary[name] = {
            "variables_en_derive": int(report["derive"].sum()),
            "part_variables_en_derive": round(float(share), 3),
            "alerte_derive": bool(share > DRIFT_SHARE_ALERT),
            "accuracy": round(float(accuracy_score(test["target"], y_pred)), 4),
            "f1_score": round(float(f1_score(test["target"], y_pred)), 4),
            "part_predite_maligne": round(float((y_pred == 0).mean()), 3),
        }
        print(f"\n=== Lot '{name}' ===")
        top = report.sort_values("p_value").head(6)
        print(top[["variable", "moy_reference", "moy_production", "ks_statistic",
                   "p_value", "psi", "derive"]].round(4).to_string(index=False))
        print(f"-> {summary[name]}")

    (RESULTS / "drift_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    print(f"\nRapports : {RESULTS}")


if __name__ == "__main__":
    main()
