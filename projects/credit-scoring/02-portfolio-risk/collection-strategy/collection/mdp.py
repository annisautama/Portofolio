"""Collection as a Markov decision process built on observed roll rates of credit card accounts.

State: delinquency bucket (1-2 or 3-5 months late) x balance band. Each month the collector picks an action; the
account then cures (pays up to date), stays, rolls to another bucket, or reaches 6+ months late and is written off.
The transition probabilities without contact are measured in the data; the effect of each contact is assumed.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

PAY = ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0"]
BILL = ["BILL_AMT6", "BILL_AMT5", "BILL_AMT4", "BILL_AMT3", "BILL_AMT2", "BILL_AMT1"]
CURE, LATE1, LATE3, WRITE_OFF = 0, 1, 2, 3
BUCKET_NAMES = {LATE1: "1-2 months late", LATE3: "3-5 months late"}
BAND_NAMES = ["low balance", "middle balance", "high balance"]


def bucket(status) -> np.ndarray:
    s = np.asarray(status)
    return np.select([s <= 0, s <= 2, s <= 5], [CURE, LATE1, LATE3], WRITE_OFF)


@dataclass
class Model:
    states: list  # (bucket, band)
    P: np.ndarray  # state x next bucket (cure, 1-2, 3-5, write-off), without contact
    balance: np.ndarray  # mean balance per state
    band_edges: np.ndarray
    start: np.ndarray  # share of September's delinquent accounts in each state
    observations: np.ndarray  # month-pairs behind each row of P

    def index(self, b: int, band: int) -> int:
        return self.states.index((b, band))


def fit(cards: pd.DataFrame, n_bands: int = 3) -> Model:
    pairs = []
    for t in range(5):
        b0, b1 = bucket(cards[PAY[t]]), bucket(cards[PAY[t + 1]])
        bal = cards[BILL[t]].to_numpy(float)
        pairs.append(pd.DataFrame({"b0": b0, "b1": b1, "bal": bal}))
    d = pd.concat(pairs)
    d = d[d.b0.isin([LATE1, LATE3]) & (d.bal > 0)]
    edges = np.quantile(d.bal, np.linspace(0, 1, n_bands + 1)[1:-1])
    d["band"] = np.searchsorted(edges, d.bal, side="right")
    states = [(b, k) for b in (LATE1, LATE3) for k in range(n_bands)]
    P = np.zeros((len(states), 4))
    balance, obs = np.zeros(len(states)), np.zeros(len(states))
    for i, (b, k) in enumerate(states):
        g = d[(d.b0 == b) & (d.band == k)]
        P[i] = np.bincount(g.b1, minlength=4) / len(g)
        balance[i], obs[i] = g.bal.mean(), len(g)
    sep = pd.DataFrame({"b": bucket(cards.PAY_0), "bal": cards.BILL_AMT1.to_numpy(float)})
    sep = sep[sep.b.isin([LATE1, LATE3]) & (sep.bal > 0)]
    sep["band"] = np.searchsorted(edges, sep.bal, side="right")
    start = np.array([((sep.b == b) & (sep.band == k)).mean() for b, k in states])
    return Model(states, P, balance, edges, start, obs)


def with_action(p: np.ndarray, uplift: float) -> np.ndarray:
    """Raise the chance to cure by `uplift` (relative); the other outcomes shrink in proportion."""
    q = p.copy()
    cure = min(p[CURE] * (1 + uplift), 0.99)
    rest = 1 - p[CURE]
    q[1:] = p[1:] * (1 - cure) / rest if rest > 0 else 0
    q[CURE] = cure
    return q


def terminal_loss(m: Model, lgd: float = config.LGD) -> np.ndarray:
    """Expected loss of an account still delinquent when the book closes: eventual write-off without contact."""
    n = len(m.states)
    Q = np.zeros((n, n))
    r = np.zeros(n)
    for i, (b, k) in enumerate(m.states):
        for nb in (LATE1, LATE3):
            Q[i, m.index(nb, k)] = m.P[i, nb]
        r[i] = m.P[i, WRITE_OFF]
    absorb = np.linalg.solve(np.eye(n) - Q, r)
    return absorb * m.balance * lgd


def step_costs(m: Model, actions=config.ACTIONS, lgd: float = config.LGD):
    """For each state and action: transition to next states and the expected cost this month."""
    names = list(actions)
    n, a = len(m.states), len(names)
    T = np.zeros((n, a, n))  # to delinquent states only; cure and write-off end the episode
    C = np.zeros((n, a))
    for i, (b, k) in enumerate(m.states):
        for j, name in enumerate(names):
            q = with_action(m.P[i], actions[name]["uplift"])
            for nb in (LATE1, LATE3):
                T[i, j, m.index(nb, k)] = q[nb]
            C[i, j] = actions[name]["cost"] + q[WRITE_OFF] * m.balance[i] * lgd
    return names, T, C


def solve(m: Model, horizon: int = config.HORIZON, actions=config.ACTIONS):
    """Optimal policy by backward induction (dynamic programming): policy[t, state] and value[t, state]."""
    names, T, C = step_costs(m, actions)
    V = terminal_loss(m)
    policy = np.zeros((horizon, len(m.states)), int)
    values = np.zeros((horizon + 1, len(m.states)))
    values[horizon] = V
    for t in range(horizon - 1, -1, -1):
        Qv = C + T @ values[t + 1]
        policy[t] = Qv.argmin(axis=1)
        values[t] = Qv.min(axis=1)
    return names, policy, values


def evaluate(m: Model, policy: np.ndarray, horizon: int = config.HORIZON, actions=config.ACTIONS) -> float:
    """Expected cost per delinquent account (loss + contact cost) of a policy[t, state], from September's mix."""
    names, T, C = step_costs(m, actions)
    V = terminal_loss(m)
    for t in range(horizon - 1, -1, -1):
        a = policy[t]
        idx = np.arange(len(m.states))
        V = C[idx, a] + np.einsum("ij,j->i", T[idx, a], V)
    return float(m.start @ V)


def q_learning(
    m: Model,
    episodes: int = config.EPISODES,
    horizon: int = config.HORIZON,
    seed: int = config.SEED,
    actions=config.ACTIONS,
    epsilon: float = config.EPSILON,
):
    """Model-free: learn the policy only from simulated collection episodes, never from the transition table.

    One action value per state (the same action every month in that state), learned by Q-learning with
    exploring starts. Returns the learned policy in the policy[t, state] form used by `evaluate`.
    """
    rng = np.random.default_rng(seed)
    names = list(actions)
    n, a = len(m.states), len(names)
    Q = np.zeros((n, a))
    visits = np.zeros((n, a))
    term = terminal_loss(m)
    probs = {(i, j): with_action(m.P[i], actions[names[j]]["uplift"]) for i in range(n) for j in range(a)}
    for _ in range(episodes):
        s, t0 = int(rng.integers(n)), int(rng.integers(horizon))  # exploring starts
        for t in range(t0, horizon):
            j = int(rng.integers(a)) if rng.random() < epsilon else int(Q[s].argmin())
            nb = rng.choice(4, p=probs[s, j])
            cost = actions[names[j]]["cost"] + (m.balance[s] * config.LGD if nb == WRITE_OFF else 0.0)
            nxt = None if nb in (CURE, WRITE_OFF) else m.index(nb, m.states[s][1])
            target = cost + (0.0 if nxt is None else term[nxt] if t == horizon - 1 else Q[nxt].min())
            visits[s, j] += 1
            Q[s, j] += (target - Q[s, j]) / visits[s, j] ** config.ALPHA_DECAY
            if nxt is None:
                break
            s = nxt
    return names, np.tile(Q.argmin(axis=1), (horizon, 1)), Q
