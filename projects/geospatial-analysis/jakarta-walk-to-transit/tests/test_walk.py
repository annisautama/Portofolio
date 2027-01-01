import json

import numpy as np
import pandas as pd
import shapely

from src import access as ac
from src import config
from src import network as nw


def _line():
    """Three street nodes in a row, 100 m apart: a - b - c."""
    edges = pd.DataFrame({"u": ["a", "b"], "v": ["b", "c"], "length_m": [100.0, 100.0]})
    nodes = pd.Index(["a", "b", "c"])
    return nw.graph(edges, nodes), np.array([[0, 0], [100, 0], [200, 0]], float)


def test_walkable_rules():
    assert not nw.walkable("motorway", None)
    assert not nw.walkable("residential", [{"access_type": "denied", "when": {"mode": ["foot"]}}])
    assert not nw.walkable("service", [{"access_type": "denied", "when": None}])            # private, nobody allowed
    assert nw.walkable("living_street", [{"access_type": "denied", "when": None},             # alley closed to cars
                                         {"access_type": "allowed", "when": {"mode": ["motorcycle"]}}])
    assert nw.walkable("footway", None)


def test_edges_split_at_connectors():
    seg = pd.DataFrame({"class": ["residential"], "access_restrictions": [None],
                        "connectors": [[{"connector_id": "a", "at": 0.0}, {"connector_id": "b", "at": 0.25},
                                        {"connector_id": "c", "at": 1.0}]],
                        "geometry": [shapely.LineString([(0, 0), (400, 0)])]})
    e = nw.build_edges(seg, lambda g: g)
    assert list(zip(e.u, e.v)) == [("a", "b"), ("b", "c")]
    assert np.allclose(e.length_m, [100, 300])


def test_parallel_edges_keep_the_shortest():
    edges = pd.DataFrame({"u": ["a", "a"], "v": ["b", "b"], "length_m": [50.0, 80.0]})
    g = nw.graph(edges, pd.Index(["a", "b"]))
    assert g[0, 1] == 50 and g[1, 0] == 50


def test_nearest_stop_adds_snap_distance_once():
    g, nxy = _line()
    # two stops next to node a, 10 m and 20 m away: the nearer one counts, the two are not added up
    d, stop = ac.nearest_stop(g, nxy, np.array([[0, 10], [0, 20]], float))
    assert np.allclose(d, [10, 110, 210], atol=1e-3)
    assert (stop == 0).all()


def test_nearest_stop_picks_the_closer_on_foot():
    g, nxy = _line()
    d, stop = ac.nearest_stop(g, nxy, np.array([[0, 0], [200, 0]], float))
    assert np.allclose(d, [0, 100, 0], atol=1e-3)
    assert stop[0] == 0 and stop[2] == 1


def test_share_beyond_ignores_unmapped_homes():
    pop = pd.DataFrame({"pop": [10.0, 30.0, 60.0]})
    walk = np.array([300.0, 1500.0, np.nan])            # 4 min, 20 min, no street within reach
    assert np.isclose(ac.share_beyond(pop, walk, 10), 30 / 40)


def test_published_metrics_are_consistent():
    m = json.loads((config.REPORTS / "metrics.json").read_text())
    for layer in m["beyond_pct"].values():
        for persona in layer.values():
            assert persona["5"] >= persona["10"] >= persona["15"]
        assert layer["Older pedestrian"]["10"] >= layer["Design value"]["10"]
    b = m["beyond_pct"]
    assert b["Any stop or station"]["Design value"]["10"] < b["BRT or rail station"]["Design value"]["10"]
    # adding rail stations can only shorten the walk to the nearest station
    assert b["BRT or rail station"]["Design value"]["10"] <= b["BRT station"]["Design value"]["10"]
    assert m["data"]["rail_stations"] > 0
    assert m["detour"]["median"] >= 1
