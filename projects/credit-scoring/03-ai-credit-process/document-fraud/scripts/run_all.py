"""Generate synthetic documents, train the forgery detector, and measure what it catches and what it misses."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docfraud import config  # noqa: E402
from docfraud import documents as D  # noqa: E402
from docfraud import forensics as F  # noqa: E402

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


def model():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=config.SEED
    )


def main() -> None:
    for p in (config.FIGURES, config.TABLES, config.REPORTS):
        p.mkdir(parents=True, exist_ok=True)
    imgs, y, kind = D.dataset(config.N_GENUINE, config.N_PER_FORGERY, seed=config.SEED)
    X = np.array([F.features(i) for i in imgs])
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=config.TEST_SIZE, stratify=kind, random_state=config.SEED)
    oof = cross_val_predict(model(), X[tr], y[tr], cv=5, method="predict_proba")[:, 1]
    threshold = float(np.quantile(oof[y[tr] == 0], 1 - config.GENUINE_FLAG_RATE))
    clf = model().fit(X[tr], y[tr])
    p = clf.predict_proba(X[te])[:, 1]
    flagged = p > threshold
    by = pd.DataFrame({"kind": kind[te], "flagged": flagged}).groupby("kind").flagged.agg(["mean", "size"])
    by.columns = ["flagged_share", "documents"]
    by.to_csv(config.TABLES / "detection_by_type.csv")

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    order = ["genuine"] + D.FORGERIES
    vals = by.reindex(order).flagged_share
    ax.bar(order, 100 * vals, color=[GREY] + [BLUE] * 4, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, 100 * v + 2, f"{100 * v:.0f} %", ha="center", fontsize=10)
    ax.set_ylabel("documents flagged for review (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Retyped amounts are caught; copied and spliced ones mostly are not", loc="left")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "01_detection_by_type.png", bbox_inches="tight")
    plt.close(fig)

    # one genuine and one forged document with the analyst's heat map
    rng = np.random.default_rng(3)
    doc = D.make(rng, "payslip")
    forged = D.forge(doc, "digit edit", rng)
    genuine = D.resave(doc.image, rng)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    for ax, im, title in zip(axes, [genuine, forged], ["Genuine (saved again)", "Net pay retyped"]):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        h = F.heatmap(im)
        big = np.kron(h, np.ones((F.B, F.B)))
        ax.imshow(
            np.ma.masked_less(big, 4),
            cmap="Oranges",
            alpha=0.55,
            vmin=0,
            vmax=12,
            extent=(0, big.shape[1], big.shape[0], 0),
        )
        ax.set_title(title, loc="left")
        ax.set_xlim(0, 620)
        ax.set_ylim(520, 0)
        ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.text(
        0.01,
        0.97,
        "What the analyst sees: blocks that do not match the rest of the page (orange)",
        fontweight="bold",
        fontsize=12,
        va="top",
    )
    fig.savefig(config.FIGURES / "02_heatmap_example.png", bbox_inches="tight")
    plt.close(fig)

    out = {
        "data": {
            "documents": len(y),
            "genuine": int((y == 0).sum()),
            "forged": int(y.sum()),
            "forgery_types": D.FORGERIES,
            "synthetic": True,
            "test_documents": len(te),
        },
        "auc_test": float(roc_auc_score(y[te], p)),
        "threshold": threshold,
        "target_genuine_flag_rate": config.GENUINE_FLAG_RATE,
        "genuine_flagged_test": float(flagged[y[te] == 0].mean()),
        "forged_caught_test": float(flagged[y[te] == 1].mean()),
        "by_type": by.round(4).to_dict(orient="index"),
    }
    (config.REPORTS / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
