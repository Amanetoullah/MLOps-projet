"""Tests unitaires : fonctions isolees de src/prepare.py et src/train.py / src/evaluate.py.

Ils n'ont besoin d'aucun fichier produit par DVC : ils construisent leurs
propres petites donnees.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluate import compute_metrics
from src.prepare import split_data
from src.train import build_model


@pytest.fixture
def toy_df():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(100, 3)), columns=["a", "b", "c"])
    df["target"] = [0] * 40 + [1] * 60
    return df


def test_split_sizes(toy_df):
    train, test = split_data(toy_df, test_size=0.2, random_state=42)
    assert len(train) == 80
    assert len(test) == 20


def test_split_no_overlap(toy_df):
    """Aucune ligne ne doit se retrouver a la fois dans train et dans test (fuite)."""
    train, test = split_data(toy_df, test_size=0.2, random_state=42)
    assert set(train.index).isdisjoint(test.index)
    assert len(train) + len(test) == len(toy_df)


def test_split_is_stratified(toy_df):
    """La proportion de classes est conservee (60 % de classe 1)."""
    train, test = split_data(toy_df, test_size=0.2, random_state=42)
    assert train["target"].mean() == pytest.approx(0.6)
    assert test["target"].mean() == pytest.approx(0.6)


def test_split_is_reproducible(toy_df):
    """Meme graine => meme decoupage."""
    train1, _ = split_data(toy_df, test_size=0.2, random_state=42)
    train2, _ = split_data(toy_df, test_size=0.2, random_state=42)
    assert train1.index.equals(train2.index)


def test_build_model_uses_params():
    model = build_model(C=0.5, max_iter=200, random_state=7)
    clf = model.named_steps["classifier"]
    assert clf.C == 0.5
    assert clf.max_iter == 200
    assert "scaler" in model.named_steps


def test_compute_metrics_perfect():
    metrics = compute_metrics([0, 1, 1, 0], [0, 1, 1, 0])
    assert metrics == {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1_score": 1.0}


def test_compute_metrics_values():
    # 1 erreur sur 4 : un 1 predit 0
    metrics = compute_metrics([0, 1, 1, 0], [0, 1, 0, 0])
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(0.5)
