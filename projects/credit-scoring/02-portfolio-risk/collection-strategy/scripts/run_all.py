"""Fit the collection model on card roll rates, solve it, learn it with Q-learning, and compare policies."""

import copy
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collection import config, mdp  # noqa: E402

BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#1F2328", "#8c8c8c"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "figure.dpi": 130,
    }
)


def state_label(m, i):
    b, k = m.states[i]
    return f"{mdp.BUCKET_NAMES[b]}, {mdp.BAND_NAMES[k]}"


def main() -> None:
    for p in (config.FIGURES, config.TABLES, config.REPORTS):
        p.mkdir(parents=True, exist_ok=True)
    m = mdp.fit(pd.read_csv(config.CARDS))
    labels = [state_label(m, i) for i in range(len(m.states))]
    trans = pd.DataFrame(
        m.P,
        index=labels,
        columns=["pays up to date", "1-2 months late", "3-5 months late", "6+ months late (write-off)"],
    )
    trans["mean balance (NT$)"] = m.balance.round(0)
    trans["month-pairs observed"] = m.observations.astype(int)
    trans.to_csv(config.TABLES / "transitions_without_contact.csv")

    names, opt, _ = mdp.solve(m)
    _, learned, q_values = mdp.q_learning(m)
    horizon, n = opt.shape
    policies = {f"Always: {a}": np.full((horizon, n), j) for j, a in enumerate(names)}
    rule = [names.index("SMS / app reminder") if b == mdp.LATE1 else names.index("Phone call") for b, _ in m.states]
    policies["Rule: SMS at 1-2 late, call at 3-5 late"] = np.tile(rule, (horizon, 1))
    policies["Q-learning (learned from simulated episodes)"] = learned
    policies["Optimal (dynamic programming)"] = opt
    cost = {k: mdp.evaluate(m, v) for k, v in policies.items()}
    comp = pd.Series(cost, name="expected cost per delinquent account (NT$)").sort_values()
    comp.to_csv(config.TABLES / "policy_comparison.csv")

    grid = pd.DataFrame(
        {"optimal": [names[a] for a in opt[0]], "q_learning": [names[a] for a in learned[0]]}, index=labels
    )
    grid.to_csv(config.TABLES / "policy_by_state.csv")

    sens = {}
    for name, change in {
        "uplifts halved": ("uplift", 0.5),
        "uplifts x 1.5": ("uplift", 1.5),
        "contact costs doubled": ("cost", 2.0),
        "contact costs halved": ("cost", 0.5),
    }.items():
        acts = copy.deepcopy(config.ACTIONS)
        for a in acts.values():
            a[change[0]] *= change[1]
        nm, pol, _ = mdp.solve(m, actions=acts)
        none = mdp.evaluate(m, np.zeros_like(pol), actions=acts)
        best = mdp.evaluate(m, pol, actions=acts)
        sens[name] = {"policy": dict(zip(labels, [nm[a] for a in pol[0]])), "saving_vs_no_contact": 1 - best / none}
    nm, pol, _ = mdp.solve(m)
    none, best = cost["Always: No contact"], cost["Optimal (dynamic programming)"]
    sens["as assumed"] = {"policy": dict(zip(labels, [nm[a] for a in pol[0]])), "saving_vs_no_contact": 1 - best / none}

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    order = comp.sort_values(ascending=False)
    colors = [BLUE if k.startswith("Optimal") else ORANGE if k.startswith("Q-") else GREY for k in order.index]
    ax.barh(order.index, order.values, color=colors, height=0.6)
    for i, v in enumerate(order.values):
        ax.text(v + 15, i, f"NT$ {v:,.0f}", va="center", fontsize=9)
    ax.set_xlabel("expected loss + contact cost per delinquent account over 12 months (NT$)")
    ax.set_title("Contacting by bucket and balance beats any single treatment", loc="left")
    ax.set_xlim(0, order.max() * 1.18)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "01_policy_comparison.png", bbox_inches="tight")
    plt.close(fig)

    out = {
        "data": {
            "source": "UCI Default of Credit Card Clients, monthly repayment status April-September 2005",
            "band_edges_nt": m.band_edges.round(0).tolist(),
            "month_pairs": int(m.observations.sum()),
        },
        "assumptions": {"actions": config.ACTIONS, "lgd": config.LGD, "horizon_months": config.HORIZON},
        "policy_cost": comp.round(1).to_dict(),
        "optimal_policy": dict(zip(labels, grid.optimal)),
        "q_learning_policy": dict(zip(labels, grid.q_learning)),
        "q_learning_gap_to_optimal": cost["Q-learning (learned from simulated episodes)"] / best - 1,
        "saving_vs_no_contact": 1 - best / none,
        "saving_vs_best_single_action": 1 - best / min(v for k, v in cost.items() if k.startswith("Always")),
        "saving_per_1000_accounts_nt": (none - best) * 1000,
        "sensitivity": sens,
    }
    (config.REPORTS / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
