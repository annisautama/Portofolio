"""Shared plot style for the notebooks and figures."""

import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PALETTE = {
    "primary": SERIES[0],
    "accent": SERIES[1],
    "muted": "#b5b5b5",
    "text": "#191919",
    "text2": "#666666",
}


def set_style():
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.edgecolor": "#9c9c9c",
            "axes.labelcolor": "#191919",
            "xtick.color": "#666666",
            "ytick.color": "#666666",
            "axes.prop_cycle": plt.cycler(color=SERIES),
        }
    )
