"""Fixtures partagees par tous les tests.

Les tests de donnees, de modele et de performance utilisent les sorties
du pipeline DVC : il faut donc lancer `dvc repro` avant `pytest`
(c'est ce que fait le workflow GitHub Actions).
"""
from pathlib import Path

import joblib
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _require(path: Path) -> Path:
    if not path.exists():
        pytest.fail(f"{path.relative_to(ROOT)} introuvable : lancer `dvc repro` avant pytest.")
    return path


@pytest.fixture(scope="session")
def params():
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def raw_df():
    return pd.read_csv(_require(ROOT / "data/raw/breast_cancer.csv"))


@pytest.fixture(scope="session")
def train_df():
    return pd.read_csv(_require(ROOT / "data/processed/train.csv"))


@pytest.fixture(scope="session")
def test_df():
    return pd.read_csv(_require(ROOT / "data/processed/test.csv"))


@pytest.fixture(scope="session")
def model():
    return joblib.load(_require(ROOT / "models/model.joblib"))
