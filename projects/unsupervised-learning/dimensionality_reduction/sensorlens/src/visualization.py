"""Shared plot style and colours."""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.config import GAS_COLORS

INK = "#2c3e50"
MUTED = "#7f8c8d"
ACCENT = "#e67e22"
BLUE = "#1f4e79"
RED = "#c0392b"
GREEN = "#27ae60"
METHOD_COLORS = {"Original (128)": "#34495e", "PCA": "#1f77b4", "UMAP": "#e67e22", "Autoencoder": "#2ca02c",
                 "LDA (supervised)": "#9467bd"}


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdc3c7",
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left", "axes.labelcolor": INK,
        "axes.grid": True, "grid.color": "#ecf0f1", "grid.linewidth": 0.8,
        "xtick.color": INK, "ytick.color": INK, "font.size": 10, "legend.frameon": False,
    })


def scatter_by(ax, R, labels, colors=None, s=4, alpha=0.6, order=None, legend=True, **kw):
    """Scatter of the first two columns of ``R`` coloured by a categorical label."""
    import numpy as np
    order = order or list(dict.fromkeys(sorted(set(labels), key=str)))
    colors = colors or GAS_COLORS
    labels = np.asarray(labels)
    for lab in order:
        m = labels == lab
        ax.scatter(R[m, 0], R[m, 1], s=s, alpha=alpha, color=colors.get(lab), label=str(lab), linewidths=0, **kw)
    if legend:
        ax.legend(markerscale=4, fontsize=8, loc="best")
    return ax
