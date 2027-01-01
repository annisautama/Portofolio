import json

import numpy as np
import pandas as pd

from src import config, experiment as ex


def _market(n_hours=48):
    """Three zones in a line, A - B - C. A has more freed drivers than requests, B the reverse, C is balanced;
    the rule sends A's drivers to B."""
    ts = pd.date_range("2024-11-01", periods=n_hours, freq="h")
    rows = []
    for t in ts:
        rows += [{"zone": 1, "ts": t, "y": 5, "dropoffs": 20, "lightgbm": 5.0, "dropoffs_4w": 20.0, "target": 2},
                 {"zone": 2, "ts": t, "y": 30, "dropoffs": 10, "lightgbm": 30.0, "dropoffs_4w": 10.0, "target": 2},
                 {"zone": 3, "ts": t, "y": 10, "dropoffs": 10, "lightgbm": 10.0, "dropoffs_4w": 10.0, "target": 3}]
    df = pd.DataFrame(rows)
    return ex.build_market(df.drop(columns="target"), df[["zone", "ts", "target"]])


def test_moving_drivers_conserves_supply():
    mk = _market()
    for share in (ex.naive_shares(mk), ex.capacity_shares(mk), np.zeros(len(mk))):
        assert np.isclose(ex.waiting_supply(mk, share).sum(), mk["dropoffs"].sum())


def test_nobody_moving_matches_requests_served_locally():
    mk = _market()
    served = np.minimum(mk["y"], mk["dropoffs"]).sum()
    assert np.isclose(ex.utilisation(mk, np.zeros(len(mk))), served / mk["dropoffs"].sum())


def test_capacity_rule_never_overfills_a_target():
    mk = _market()
    share = ex.capacity_shares(mk)
    inflow = np.bincount(mk["tgt"], weights=share * mk["dropoffs_4w"] * mk["moves"], minlength=len(mk))
    gap = np.maximum(0, mk["lightgbm"] - mk["dropoffs_4w"]).to_numpy()
    assert (inflow <= gap + 1e-9).all()
    assert ex.utilisation(mk, share) > ex.utilisation(mk, np.zeros(len(mk)))


def test_switchback_estimates_zero_when_the_rule_never_moves_anyone():
    mk = _market()
    region = mk["zone"].to_numpy()
    est = ex.switchback(mk, region, np.zeros(len(mk)), block_hours=2, n_sim=20)
    assert np.allclose(est, 0)


def test_published_experiment_summary_is_consistent():
    s = json.loads((config.REPORTS_DIR / "final_metrics.json").read_text())["ride_hailing"]["experiment"]
    assert s["capacity_change_pct"]["0.5"] > 0 > s["naive_change_pct"]["0.5"]
    assert s["chosen_design"]["regions"] == 24
    weeks = {p["weeks"]: p["mde"] for p in s["power"]}
    assert weeks[1] > weeks[4] > weeks[8]
