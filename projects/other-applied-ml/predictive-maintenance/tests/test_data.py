import pytest

from src import config
from src.data_loader import load_raw, validate


@pytest.fixture(scope="module")
def df():
    return load_raw()


def test_schema_and_size(df):
    assert df.shape == (10_000, 14)


def test_validation_report(df):
    report = validate(df)
    assert report["missing_values"] == 0
    assert report["duplicate_rows"] == 0
    assert report["failures"] == 339


def test_target_is_binary(df):
    assert set(df[config.TARGET].unique()) == {0, 1}


def test_validate_rejects_missing_column(df):
    with pytest.raises(ValueError):
        validate(df.drop(columns=["Torque [Nm]"]))
