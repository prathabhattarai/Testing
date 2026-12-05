"""Folium map building for damage reports. Only real coordinates are plotted."""

from __future__ import annotations

import folium

from src.ui import DAMAGE_CLASS_COLORS, THEME_COLORS

CATEGORY_COLORS = {
    **DAMAGE_CLASS_COLORS,
    "No damage": THEME_COLORS["success"],
}
DEFAULT_COLOR = THEME_COLORS["muted"]


def has_valid_coordinates(r: dict) -> bool:
    lat, lon = r.get("latitude"), r.get("longitude")
    if lat is None or lon is None:
        return False
    try:
        lat = float(lat); lon = float(lon)
    except (TypeError, ValueError):
        return False
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def build_damage_map(reports: list[dict], *, center: list[float] | None = None, zoom: int | None = None) -> folium.Map:
    """Build a Folium OSM map. Reports without valid coordinates are skipped.

    Never invents coordinates. If no located reports, uses a neutral world view.
    """
    located = [r for r in reports if has_valid_coordinates(r)]
    if center is not None:
        map_center = center
    elif located:
        map_center = [sum(float(r["latitude"]) for r in located) / len(located),
                      sum(float(r["longitude"]) for r in located) / len(located)]
    else:
        map_center = [20.0, 0.0]
    map_zoom = zoom if zoom is not None else (12 if located else 2)

    fmap = folium.Map(location=map_center, zoom_start=map_zoom, tiles="OpenStreetMap")
    for r in located:
        cat = r.get("detection_category") or "Unknown"
        color = CATEGORY_COLORS.get(cat, DEFAULT_COLOR)
        approx = bool(r.get("location_approximate", 1))
        popup_html = (
            f"<div style='font-family:sans-serif;min-width:180px'>"
            f"<b>Report #{r.get('report_id','?')}</b><br>"
            f"<b>Damage:</b> {cat}<br>"
            f"<b>Status:</b> {r.get('review_status','')}<br>"
            f"<b>When:</b> {r.get('timestamp','')}<br>"
            f"<b>Lat/Lon:</b> {r.get('latitude')}, {r.get('longitude')}<br>"
            f"<b>Source:</b> {r.get('location_source','unknown')}<br>"
            f"<b>Approximate:</b> {'Yes' if approx else 'No (verified GPS)'}"
            f"</div>"
        )
        folium.CircleMarker(
            location=[float(r["latitude"]), float(r["longitude"])],
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"#{r.get('report_id','?')} · {cat}",
            radius=8,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            weight=2,
        ).add_to(fmap)
    return fmap
