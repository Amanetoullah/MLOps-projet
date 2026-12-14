"""Chargement et séparation des données."""
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_data():
    """Charge le dataset Breast Cancer et sauvegarde une copie brute dans data/raw."""
    df = load_breast_cancer(as_frame=True).frame
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    df.to_csv("data/raw/breast_cancer.csv", index=False)
    return df


def split_data(df, test_size, random_state):
    """Sépare en train/test de façon reproductible (graine fixe + stratification)."""
    X = df.drop(columns=["target"])
    y = df["target"]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
