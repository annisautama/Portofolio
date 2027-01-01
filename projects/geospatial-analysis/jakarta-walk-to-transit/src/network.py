"""Walking network of Jakarta from Overture Maps transportation data.

A segment becomes one or more edges between its connectors. Lengths are measured in metres in UTM zone 48S.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shapely
import shapely.ops
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

UTM = 32748          # WGS 84 / UTM zone 48S: metres, Jakarta
NOT_WALKABLE = {"motorway"}


def walkable(cls: str, rules) -> bool:
    """False for toll roads, segments that deny pedestrians, and private segments that allow nobody."""
    if cls in NOT_WALKABLE:
        return False
    if rules is None:
        return True
    denied_all, allowed_any = False, False
    for r in rules:
        when = r.get("when") or {}
        modes = when.get("mode")
        modes = list(modes) if modes is not None else []
        if r["access_type"] == "denied" and "foot" in modes:
            return False
        if r["access_type"] == "denied" and not modes and not when.get("using"):
            denied_all = True
        if r["access_type"] == "allowed":
            allowed_any = True
    return not (denied_all and not allowed_any)


def build_edges(segments: pd.DataFrame, to_utm) -> pd.DataFrame:
    """Split each walkable segment at its connectors.

    ``segments`` needs columns class, access_restrictions, connectors and geometry (shapely, WGS 84).
    ``to_utm`` is a function projecting a shapely geometry to UTM metres. Returns one row per edge with the two
    connector ids, the length in metres and the edge geometry in WGS 84."""
    rows = []
    for cls, rules, conns, geom in zip(segments["class"], segments["access_restrictions"],
                                       segments["connectors"], segments["geometry"]):
        if conns is None or len(conns) < 2 or not walkable(cls, rules):
            continue
        conns = sorted(((c["at"], c["connector_id"]) for c in conns))
        g_m = to_utm(geom)
        total = g_m.length
        for (a0, c0), (a1, c1) in zip(conns[:-1], conns[1:]):
            if c0 == c1 or a1 <= a0:
                continue
            part = shapely.ops.substring(geom, a0, a1, normalized=True)
            rows.append((c0, c1, (a1 - a0) * total, cls, part))
    return pd.DataFrame(rows, columns=["u", "v", "length_m", "class", "geometry"])


def graph(edges: pd.DataFrame, node_index: pd.Index) -> csr_matrix:
    """Undirected sparse graph with edge lengths in metres; parallel edges keep the shortest."""
    u = node_index.get_indexer(edges["u"])
    v = node_index.get_indexer(edges["v"])
    w = edges["length_m"].to_numpy(float)
    n = len(node_index)
    df = pd.DataFrame({"a": np.r_[u, v], "b": np.r_[v, u], "w": np.r_[w, w]})
    df = df[df.a != df.b].groupby(["a", "b"], as_index=False)["w"].min()
    return csr_matrix((df.w.to_numpy(), (df.a.to_numpy(), df.b.to_numpy())), shape=(n, n))


def distance_to_nearest(g: csr_matrix, sources: np.ndarray, limit: float = np.inf) -> np.ndarray:
    """Walking distance in metres from every node to the nearest source node (multi-source Dijkstra)."""
    d = dijkstra(g, directed=False, indices=np.unique(sources), min_only=True, limit=limit)
    return d
