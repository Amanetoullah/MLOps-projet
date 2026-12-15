"""Tests du modele et test d'integration de la chaine complete."""
import numpy as np

from src.prepare import split_data
from src.train import build_model


def test_model_predicts_binary(model, test_df):
    X = test_df.drop(columns=["target"])
    preds = model.predict(X)
    assert len(preds) == len(X)
    assert set(np.unique(preds)) <= {0, 1}


def test_model_probabilities_valid(model, test_df):
    X = test_df.drop(columns=["target"])
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.all(np.isfinite(proba))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_model_expects_30_features(model):
    assert model.n_features_in_ == 30


def test_model_is_deterministic(model, test_df):
    X = test_df.drop(columns=["target"])
    assert np.array_equal(model.predict(X), model.predict(X))


def test_pipeline_end_to_end(raw_df, params):
    """Integration : preparer -> entrainer -> predire, sans passer par les fichiers."""
    train, test = split_data(raw_df, params["prepare"]["test_size"], params["prepare"]["random_state"])
    p = params["train"]
    model = build_model(p["C"], p["max_iter"], p["random_state"])
    model.fit(train.drop(columns=["target"]), train["target"])
    preds = model.predict(test.drop(columns=["target"]))
    assert len(preds) == len(test)
