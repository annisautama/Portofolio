"""Paths and fixed choices, set before looking at results."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
REPORTS = ROOT / "reports"

BBOX = (106.68, -6.38, 106.98, -6.08)        # mainland DKI Jakarta with a margin (lon/lat)
OVERTURE_RELEASE = "2026-12-16.0"

# Walking speeds in metres per second.
SPEEDS = {
    "Design value": 1.25,        # design speed cited by Giannoulaki & Christoforou (2024)
    "Older pedestrian": 0.91,    # 3.0 ft/s, recommended where older pedestrians are present (Fitzpatrick et al., 2006)
}
SPEED = SPEEDS["Design value"]
BUDGETS_MIN = (5, 10, 15)
SNAP_MAX_M = 250      # a home or stop farther than this from any walkable street is not snapped

# Urban rail stations kept from OpenStreetMap (via Overture). Stations tagged with the intercity network "KAI" are kept
# only where KRL commuter trains also stop; Gambir (intercity only), Jakarta Gudang (freight) and the Whoosh high-speed
# station are left out.
RAIL_NETWORKS = {"KAI Commuter", "MRT Jakarta", "LRT Jakarta", "LRT Jabodebek"}
RAIL_EXTRA_KRL = {"Jakarta Kota", "Jatinegara", "Pasar Senen"}
