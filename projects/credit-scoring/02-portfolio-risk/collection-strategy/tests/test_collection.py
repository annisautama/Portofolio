import json

import numpy as np
import pandas as pd

from collection import config, mdp


def _model():
    states = [(1, 0), (1, 1), (2, 0), (2, 1)]
    P = np.array([[0.4, 0.5, 0.1, 0.0], [0.2, 0.7, 0.1, 0.0], [0.2, 0.3, 0.45, 0.05], [0.1, 0.3, 0.5, 0.1]])
    return mdp.Model(
        states,
        P,
        np.array([5000.0, 80000.0, 5000.0, 80000.0]),
        np.array([20000.0]),
        np.array([0.4, 0.4, 0.1, 0.1]),
        np.ones(4),
    )


def test_action_raises_cure_and_keeps_probabilities():
    q = mdp.with_action(np.array([0.2, 0.5, 0.2, 0.1]), 0.5)
    assert np.isclose(q.sum(), 1) and np.isclose(q[0], 0.3)
    assert np.isclose(q[3] / q[1], 0.1 / 0.5)


def test_dynamic_programming_beats_every_fixed_policy():
    m = _model()
    names, opt, _ = mdp.solve(m)
    best = mdp.evaluate(m, opt)
    for j in range(len(names)):
        assert best <= mdp.evaluate(m, np.full_like(opt, j)) + 1e-9


def test_high_balances_get_more_contact_than_low():
    m = _model()
    names, opt, _ = mdp.solve(m)
    cost = [config.ACTIONS[names[a]]["cost"] for a in opt[0]]
    assert cost[1] >= cost[0] and cost[3] >= cost[2]


def test_q_learning_gets_close_to_the_optimum():
    m = _model()
    _, opt, _ = mdp.solve(m)
    _, learned, _ = mdp.q_learning(m, episodes=40_000)
    assert mdp.evaluate(m, learned) <= 1.05 * mdp.evaluate(m, opt)


def test_published_metrics():
    r = json.loads((config.REPORTS / "metrics.json").read_text())
    c = r["policy_cost"]
    assert min(c, key=c.get) == "Optimal (dynamic programming)"
    assert r["q_learning_gap_to_optimal"] < 0.05
    assert r["saving_vs_no_contact"] > 0
    assert len(pd.read_csv(config.TABLES / "transitions_without_contact.csv")) == 6
