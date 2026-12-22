"""Tests de donnees : schema, valeurs manquantes, doublons, decoupage."""
import pytest

N_FEATURES = 30
N_ROWS = 569


def test_raw_shape(raw_df):
    assert raw_df.shape == (N_ROWS, N_FEATURES + 1)


def test_target_column(raw_df):
    assert "target" in raw_df.columns
    assert set(raw_df["target"].unique()) == {0, 1}


def test_no_missing_values(raw_df, train_df, test_df):
    for df in (raw_df, train_df, test_df):
        assert df.isna().sum().sum() == 0


def test_features_are_numeric(raw_df):
    features = raw_df.drop(columns=["target"])
    assert all(dtype.kind in "fi" for dtype in features.dtypes)


def test_no_duplicate_rows(raw_df):
    assert not raw_df.duplicated().any()


def test_same_columns_train_test(train_df, test_df):
    assert list(train_df.columns) == list(test_df.columns)


def test_split_matches_params(params, raw_df, train_df, test_df):
    assert len(train_df) + len(test_df) == len(raw_df)
    expected_test = params["prepare"]["test_size"] * len(raw_df)
    assert abs(len(test_df) - expected_test) <= 1


def test_no_leakage_between_train_and_test(train_df, test_df):
    """Aucune ligne identique ne doit apparaitre dans les deux jeux."""
    merged = train_df.merge(test_df, how="inner")
    assert merged.empty


def test_class_balance_preserved(train_df, test_df):
    assert train_df["target"].mean() == pytest.approx(test_df["target"].mean(), abs=0.02)
