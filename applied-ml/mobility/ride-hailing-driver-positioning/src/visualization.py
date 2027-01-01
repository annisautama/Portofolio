"""Plot style, static maps and the interactive Folium map."""
from __future__ import annotations

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from src.profiling import COLORS, NOT_CLUSTERED, NOT_CLUSTERED_COLOR

INK = "#2c3e50"
MUTED = "#7f8c8d"
ACCENT = "#e67e22"
BLUE = "#1f4e79"


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdc3c7",
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left", "axes.labelcolor": INK,
        "axes.grid": True, "grid.color": "#ecf0f1", "grid.linewidth": 0.8,
        "xtick.color": INK, "ytick.color": INK, "font.size": 10, "legend.frameon": False,
    })


def archetype_map(zones: gpd.GeoDataFrame, archetype: pd.Series, ax=None, title: str | None = None,
                  legend: bool = True, order: list[str] | None = None):
    """Choropleth of archetypes; zones without an archetype are drawn in light grey."""
    gdf = zones.set_index("LocationID").join(archetype.rename("archetype"))
    gdf["archetype"] = gdf["archetype"].fillna(NOT_CLUSTERED)
    colors = {**COLORS, NOT_CLUSTERED: NOT_CLUSTERED_COLOR}
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 9))
    gdf.plot(color=gdf["archetype"].map(colors).fillna("#999999"), ax=ax, edgecolor="white", linewidth=0.3)
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    if legend:
        names = order or [a for a in COLORS if a in set(gdf["archetype"])]
        handles = [Patch(color=colors[a], label=a) for a in names] + [Patch(color=NOT_CLUSTERED_COLOR, label=NOT_CLUSTERED)]
        ax.legend(handles=handles, loc="upper left", fontsize=9)
    return ax


def value_map(zones: gpd.GeoDataFrame, values: pd.Series, ax=None, cmap: str = "Blues", title: str | None = None,
              label: str | None = None, **kw):
    gdf = zones.set_index("LocationID").join(values.rename("value"))
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    gdf.plot(color="#f2f3f4", ax=ax, edgecolor="white", linewidth=0.3)
    gdf.dropna(subset=["value"]).plot(column="value", cmap=cmap, ax=ax, edgecolor="white", linewidth=0.3, legend=True,
                                       legend_kwds={"shrink": 0.6, "label": label or ""}, **kw)
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    return ax


def folium_map(zones: gpd.GeoDataFrame, table: pd.DataFrame, path) -> folium.Map:
    """Interactive map: colour = archetype, tooltip = zone facts."""
    gdf = zones.merge(table.drop(columns=["borough", "zone_name"], errors="ignore"), left_on="LocationID", right_index=True, how="left")
    gdf["archetype"] = gdf["archetype"].fillna(NOT_CLUSTERED)
    colors = {**COLORS, NOT_CLUSTERED: NOT_CLUSTERED_COLOR}
    for c in ["daily_trips", "avg_distance_mi", "night_share_pct", "airport_share_pct"]:
        gdf[c] = gdf[c].round(1)
    m = folium.Map(location=[40.71, -73.93], zoom_start=11, tiles="cartodbpositron")
    folium.GeoJson(
        gdf[["LocationID", "zone", "borough", "archetype", "daily_trips", "avg_distance_mi", "night_share_pct",
             "airport_share_pct", "geometry"]],
        style_function=lambda f: {"fillColor": colors.get(f["properties"]["archetype"], "#999"), "color": "white",
                                  "weight": 0.6, "fillOpacity": 0.75},
        highlight_function=lambda f: {"weight": 2.5, "color": "#2c3e50"},
        tooltip=folium.GeoJsonTooltip(
            fields=["zone", "borough", "archetype", "daily_trips", "avg_distance_mi", "night_share_pct", "airport_share_pct"],
            aliases=["Zone", "Borough", "Archetype", "Taxi trips / day", "Avg distance (mi)", "Night share %", "Airport share %"]),
    ).add_to(m)
    legend = "".join(f'<div><span style="background:{c};width:12px;height:12px;display:inline-block;margin-right:6px"></span>{a}</div>'
                     for a, c in colors.items())
    m.get_root().html.add_child(folium.Element(
        f'<div style="position:fixed;bottom:24px;left:24px;z-index:9999;background:white;padding:10px 12px;'
        f'border-radius:6px;font:12px sans-serif;box-shadow:0 1px 4px rgba(0,0,0,.3)"><b>Mobility archetype</b>{legend}</div>'))
    m.save(str(path))
    return m
