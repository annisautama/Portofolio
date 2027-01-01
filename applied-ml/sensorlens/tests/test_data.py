import numpy as np

from src import config
from src.data_loader import parse_batch_file, parse_line


def test_parse_line_libsvm_format():
    line = "3;250.000000 " + " ".join(f"{i}:{i * 0.5}" for i in range(1, 129))
    gas, conc, v = parse_line(line)
    assert gas == 3 and conc == 250.0
    assert v.shape == (128,) and v[0] == 0.5 and v[-1] == 64.0


def test_parse_batch_file(tmp_path):
    p = tmp_path / "batch1.dat"
    p.write_text("\n".join(f"{g};10.0 " + " ".join(f"{i}:{g + i}" for i in range(1, 129)) for g in (1, 2)) + "\n")
    df = parse_batch_file(p, 1)
    assert list(df.columns[:4]) == ["batch", "order_in_batch", "gas_id", "concentration"]
    assert df.shape == (2, 4 + 128)
    assert df[config.FEATURE_NAMES].notna().all().all()


def test_feature_names_layout():
    assert len(config.FEATURE_NAMES) == 16 * 8
    assert config.FEATURE_NAMES[0] == "s01_dR" and config.FEATURE_NAMES[-1] == "s16_ema_decay_0.1"
    assert set(config.REFERENCE_BATCHES).isdisjoint(config.DEPLOYMENT_BATCHES)
