import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data.validate import clean, load_raw  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    if not config.RAW_PATH.exists():
        from src.data.generate_data import main
        main()
    return load_raw()


@pytest.fixture(scope="session")
def clean_df(raw):
    return clean(raw)


@pytest.fixture(scope="session")
def artifacts_available():
    return config.FORECASTER_PATH.exists() and config.ANOMALY_PATH.exists()
