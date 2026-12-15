"""Tests de performance : seuils minimaux bloquants.

Si le modele passe sous ces seuils, pytest echoue et la CI devient rouge.
"""
import json
from pathlib import Path

import pytest

from src.evaluate import compute_metrics

MIN_ACCURACY = 0.90
MIN_F1 = 0.90
METRICS_PATH = Path(__file__).resolve().parents[1] / "reports/metrics.json"


@pytest.fixture(scope="module")
def metrics(model, test_df):
    X = test_df.drop(columns=["target"])
    return compute_metrics(test_df["target"], model.predict(X))


def test_accuracy_threshold(metrics):
    assert metrics["accuracy"] >= MIN_ACCURACY, f"accuracy {metrics['accuracy']:.3f} < {MIN_ACCURACY}"


def test_f1_threshold(metrics):
    assert metrics["f1_score"] >= MIN_F1, f"f1 {metrics['f1_score']:.3f} < {MIN_F1}"


def test_better_than_majority_baseline(metrics, test_df):
    """Le modele doit battre le classifieur naif qui predit toujours la classe majoritaire."""
    baseline = max(test_df["target"].mean(), 1 - test_df["target"].mean())
    assert metrics["accuracy"] > baseline


def test_reported_metrics_match(metrics):
    """reports/metrics.json (ecrit par DVC) doit correspondre au modele courant."""
    with open(METRICS_PATH, encoding="utf-8") as f:
        reported = json.load(f)
    for name, value in metrics.items():
        assert reported[name] == pytest.approx(value)
