import json

import numpy as np

from docfraud import config
from docfraud import documents as D
from docfraud import forensics as F


def test_documents_are_marked_synthetic_and_deterministic():
    a = D.make(np.random.default_rng(5))
    b = D.make(np.random.default_rng(5))
    assert np.array_equal(np.asarray(a.image), np.asarray(b.image))
    assert a.image.size == (D.W, D.H) and a.amount > 0


def test_every_forgery_changes_the_amount_area_only():
    rng = np.random.default_rng(2)
    doc = D.make(rng, "payslip")
    x0, y0, x1, y1 = doc.amount_box
    for how in D.FORGERIES:
        f = np.asarray(D.forge(doc, how, rng, donor=D.make(rng)), float)
        g = np.asarray(doc.image, float)
        inside = np.abs(f - g)[y0:y1, x0 - 30 : x1].mean()
        outside = np.abs(f - g)[: y0 - 40].mean()
        assert inside > 3 * outside, how


def test_features_have_fixed_length_and_flag_a_retyped_amount():
    rng = np.random.default_rng(4)
    doc = D.make(rng, "payslip")
    x = F.features(doc.image)
    assert len(x) == len(F.FEATURE_NAMES) and np.isfinite(x).all()
    forged = D.forge(doc, "font mismatch", rng)
    h = F.heatmap(forged)
    x0, y0, x1, y1 = doc.amount_box
    rows, cols = slice(y0 // F.B, y1 // F.B + 1), slice((x0 - 30) // F.B, x1 // F.B + 1)
    assert h[rows, cols].max() >= np.percentile(h, 99)


def test_published_metrics():
    m = json.loads((config.REPORTS / "metrics.json").read_text())
    assert m["data"]["synthetic"] is True
    assert m["genuine_flagged_test"] <= 2 * m["target_genuine_flag_rate"]
    assert m["by_type"]["digit edit"]["flagged_share"] > m["by_type"]["genuine"]["flagged_share"]
