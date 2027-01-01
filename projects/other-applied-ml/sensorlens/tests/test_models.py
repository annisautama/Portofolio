import numpy as np
import pytest

from src import config
from src.drift import DriftMonitor, centroid_drift, energy_distance
from src.evaluation import label_budget_recalibration, neighbourhood_preservation
from src.models import PCAReducer
from src.preprocessing import SignedLogScaler, features, per_batch_standardise


def test_signed_log_scaler_roundtrip():
    X = np.array([[-1000.0, 0.0, 5.0], [10.0, 2.0, 1e5], [3.0, -4.0, 7.0]])
    s = SignedLogScaler().fit(X)
    Z = s.transform(X)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(s.inverse_transform(Z), X)


def test_pca_reconstruction_decreases_with_dimension(synthetic):
    Z = SignedLogScaler().fit_transform(features(synthetic))
    e = [PCAReducer(d).fit(Z).reconstruction_error(Z).mean() for d in (1, 4, 16)]
    assert e[0] > e[1] > e[2] >= 0


def test_autoencoder_shapes_and_save(tmp_path, synthetic):
    pytest.importorskip("torch")
    from src.models import AutoencoderReducer
    Z = SignedLogScaler().fit_transform(features(synthetic))
    ae = AutoencoderReducer(4, epochs=5).fit(Z)
    assert ae.transform(Z).shape == (len(Z), 4)
    assert ae.reconstruction_error(Z).shape == (len(Z),)
    ae.save(tmp_path / "ae.pt")
    assert np.allclose(AutoencoderReducer.load(tmp_path / "ae.pt").transform(Z), ae.transform(Z), atol=1e-6)


def test_drift_monitor_flags_shifted_batch(synthetic):
    X, b = features(synthetic), synthetic.batch.to_numpy()
    mon = DriftMonitor(alarm_ratio=2.0).fit(X[b == 1])
    same, shifted = mon.score(X[b == 2]), mon.score(X[b == 3])
    assert shifted["reconstruction_ratio"] > same["reconstruction_ratio"]
    assert shifted["mean_shift"] > same["mean_shift"]
    assert shifted["alarm"]


def test_energy_distance_and_centroid_drift(synthetic):
    Z = SignedLogScaler().fit_transform(features(synthetic))
    b, y = synthetic.batch.to_numpy(), synthetic.gas.to_numpy()
    assert energy_distance(Z[b == 1], Z[b == 3]) > energy_distance(Z[b == 1], Z[b == 2])
    cd = centroid_drift(Z, y, b, reference=(1,))
    assert cd.groupby("batch").distance.median()[3] > cd.groupby("batch").distance.median()[2]


def test_per_batch_standardise_removes_offset(synthetic):
    Zp = per_batch_standardise(synthetic, features(synthetic))
    for _, idx in synthetic.groupby("batch").indices.items():
        assert np.allclose(Zp[idx].mean(axis=0), 0, atol=1e-9)


def test_label_budget_recalibration_uses_new_labels(synthetic):
    Z = SignedLogScaler().fit_transform(features(synthetic))
    y, b = synthetic.gas.to_numpy(), synthetic.batch.to_numpy()
    r0 = label_budget_recalibration(Z, y, b, 0, base_batches=(1,), test_batches=(3,))
    r5 = label_budget_recalibration(Z, y, b, 5, base_batches=(1,), test_batches=(3,))
    assert r0.n_labels.iloc[0] == 0 and r5.n_labels.iloc[0] == 15
    assert r5.macro_f1.iloc[0] >= r0.macro_f1.iloc[0]


def test_neighbourhood_preservation_identity():
    X = np.random.default_rng(0).normal(size=(60, 5))
    assert neighbourhood_preservation(X, X, k=5) == 1.0
