"""Etape 1 du pipeline : preparation des donnees.

Entree  : dataset Breast Cancer (scikit-learn) + params.yaml (section prepare)
Sorties : data/raw/breast_cancer.csv, data/processed/train.csv, data/processed/test.csv
"""
from pathlib import Path

import pandas as pd
import yaml
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/raw/breast_cancer.csv")
PROCESSED_DIR = Path("data/processed")


def load_raw_data() -> pd.DataFrame:
    """Charge le dataset brut et en garde une copie dans data/raw."""
    df = load_breast_cancer(as_frame=True).frame
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PATH, index=False)
    return df


def split_data(df: pd.DataFrame, test_size: float, random_state: int):
    """Separation train/test reproductible (graine fixe + stratification)."""
    return train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["target"]
    )


def main():
    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)["prepare"]

    df = load_raw_data()
    train, test = split_data(df, params["test_size"], params["random_state"])

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)
    print(f"Preparation terminee : {len(train)} lignes train, {len(test)} lignes test.")


if __name__ == "__main__":
    main()
