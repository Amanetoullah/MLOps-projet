"""Tests de la regle de validation du Model Registry (TP4).

Ils ne demandent pas de serveur MLflow : ils tournent aussi dans la CI.
"""
from registry.common import evaluate, passes_thresholds


def test_passes_when_both_thresholds_met():
    assert passes_thresholds({"accuracy": 0.95, "f1_score": 0.96})


def test_rejected_when_accuracy_too_low():
    assert not passes_thresholds({"accuracy": 0.85, "f1_score": 0.96})


def test_rejected_when_f1_too_low():
    assert not passes_thresholds({"accuracy": 0.95, "f1_score": 0.80})


def test_threshold_is_inclusive():
    assert passes_thresholds({"accuracy": 0.90, "f1_score": 0.90})


def test_current_model_passes_validation(model, test_df):
    X, y = test_df.drop(columns=["target"]), test_df["target"]
    assert passes_thresholds(evaluate(model, X, y))
