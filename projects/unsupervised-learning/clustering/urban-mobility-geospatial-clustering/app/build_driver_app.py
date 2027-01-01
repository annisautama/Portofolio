"""Build the 'Where to wait?' driver-app prototype: one offline HTML page with the data embedded.

Inputs: outputs/tables/where_to_wait.csv (notebook 10), zone polygons, lookup, adjacency and archetypes.
Usage:  python app/build_driver_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from shapely.geometry import mapping  # noqa: E402

from src import config  # noqa: E402
from src.data_loader import load_adjacency, load_lookup, load_zones  # noqa: E402
from src.positioning import MIN_GAIN  # noqa: E402
from src.profiling import COLORS  # noqa: E402

TEMPLATE = ROOT / "app" / "driver_app_template.html"
OUT = ROOT / "app" / "driver_app.html"


def _round(coords):
    if isinstance(coords[0], (float, int)):
        return [round(coords[0], 4), round(coords[1], 4)]
    return [_round(c) for c in coords]


def payload() -> dict:
    ww = pd.read_csv(config.TABLES_DIR / "where_to_wait.csv")
    zones = load_zones()
    zones["geometry"] = zones.geometry.simplify(0.0004, preserve_topology=True)
    lookup = load_lookup().set_index("LocationID")
    arch = pd.read_csv(config.TABLES_DIR / "zone_archetypes.csv").set_index("zone")["archetype"]
    served = set(ww["zone"])
    feats = []
    for _, z in zones.iterrows():
        if z.geometry is None or z.geometry.is_empty or z["borough"] == "EWR":
            continue
        g = mapping(z.geometry)
        feats.append({"id": int(z["LocationID"]), "type": g["type"], "coords": _round(g["coordinates"]),
                      "served": int(z["LocationID"]) in served})
    names = {int(i): {"zone": r.Zone, "borough": r.Borough, "archetype": arch.get(i, None)}
             for i, r in lookup.iterrows() if int(i) in served}
    # score per zone, by [weekend][hour], plus requests/hour and pay per trip
    table = {}
    for (zone, wk), d in ww.groupby(["zone", "weekend"]):
        d = d.sort_values("hour")
        t = table.setdefault(int(zone), {"pay": round(float(d["pay_per_trip"].iloc[0]), 2)})
        t["s" + str(wk)] = [round(float(x), 3) for x in d["score"]]
        t["r" + str(wk)] = [round(float(x), 1) for x in d["requests"]]
    adj = load_adjacency()
    nb: dict[int, list[int]] = {}
    for a, b in adj.itertuples(index=False):
        if a in served and b in served:
            nb.setdefault(int(a), []).append(int(b))
            nb.setdefault(int(b), []).append(int(a))
    metrics = json.loads((config.REPORTS_DIR / "final_metrics.json").read_text())["ride_hailing"]
    return {"zones": feats, "names": names, "table": table, "neighbours": nb, "min_gain": MIN_GAIN,
            "colors": COLORS, "metrics": {"gain_pct": metrics["positioning"]["gain_vs_stay_pct"],
                                          "wape": metrics["forecast"]["wape_zone_hour_pct"]["lightgbm"],
                                          "scale_pct": metrics["experiment"]["global_effect_pct"]}}


def main() -> None:
    data = json.dumps(payload(), separators=(",", ":"))
    OUT.write_text(TEMPLATE.read_text().replace("__DATA__", data))
    print("wrote", OUT, f"{OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
