"""Walking access to transit: snap homes and stops to the street network, then walk along it."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from src import config
from src import network as nw

_TR = Transformer.from_crs(4326, nw.UTM, always_xy=True)


def project(lon, lat) -> np.ndarray:
    x, y = _TR.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.c_[x, y]


def snap(points_xy: np.ndarray, nodes_xy: np.ndarray, max_m: float = config.SNAP_MAX_M):
    """Nearest street node of each point and the straight distance to it; -1 where farther than ``max_m``."""
    d, i = cKDTree(nodes_xy).query(points_xy, distance_upper_bound=max_m)
    i = np.where(np.isfinite(d), i, -1)
    return i, np.where(np.isfinite(d), d, np.nan)


def nearest_stop(g, nodes_xy, stops_xy) -> tuple[np.ndarray, np.ndarray]:
    """Walking distance (m) from every street node to the nearest stop, and that stop's row number.

    Each stop becomes a virtual node joined to its nearest street node by the straight snap distance, so several
    stops on one street node stay separate (a single joined source would add their snap distances together)."""
    idx, off = snap(stops_xy, nodes_xy)
    ok = np.flatnonzero(idx >= 0)
    n, k = g.shape[0], len(ok)
    link = csr_matrix((off[ok] + 1e-6, (np.arange(k), idx[ok])), shape=(k, n))
    big = vstack([hstack([g, link.T]), hstack([link, csr_matrix((k, k))])]).tocsr()
    d, _, src = dijkstra(big, directed=False, indices=n + np.arange(k), min_only=True, return_predecessors=True)
    stop = np.where(src >= n, ok[np.clip(src - n, 0, k - 1)], -1)
    return d[:n], stop[:n]


def walk_to_nearest(g, nodes_xy, stops_xy) -> np.ndarray:
    """Walking distance (m) from every street node to the nearest stop."""
    return nearest_stop(g, nodes_xy, stops_xy)[0]


def home_walk(pop: pd.DataFrame, nodes_xy, node_dist) -> np.ndarray:
    """Walking distance (m) from each population cell: snap to the nearest street, then along the network."""
    idx, off = snap(project(pop.lon, pop.lat), nodes_xy)
    return np.where(idx >= 0, off + node_dist[np.maximum(idx, 0)], np.nan)


def minutes(metres, speed: float = config.SPEED):
    return np.asarray(metres) / speed / 60


def share_beyond(pop: pd.DataFrame, walk_m, budget_min: float, speed: float = config.SPEED) -> float:
    """Share of residents whose walk to the nearest stop takes longer than ``budget_min``.

    Residents more than SNAP_MAX_M from any mapped street (walk is NaN) are left out of both counts."""
    walk_m = np.asarray(walk_m, float)
    ok = np.isfinite(walk_m)
    w = pop["pop"].to_numpy(float)[ok]
    return float(w[minutes(walk_m[ok], speed) > budget_min].sum() / w.sum())
