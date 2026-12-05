"""Page 4 — Interactive Damage Map (Folium + OpenStreetMap)."""

from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

import config
from src.database import REVIEW_STATUSES, init_db, list_reports
from src.mapping import CATEGORY_COLORS, build_damage_map, has_valid_coordinates
from src.ui import apply_theme, class_label, hero, section_heading

apply_theme()
init_db()

hero(
    "Interactive damage map",
    "Real reported locations on OpenStreetMap — no invented coordinates",
    icon="map",
)

f1, f2 = st.columns(2)
category_filter = f1.selectbox("Damage category", ["All"] + config.DAMAGE_CLASSES + ["No damage"])
status_filter = f2.selectbox("Review status", ["All"] + REVIEW_STATUSES)

reports = list_reports()

def keep(r):
    if category_filter != "All" and (r.get("detection_category") or "") != category_filter:
        return False
    if status_filter != "All" and r.get("review_status") != status_filter:
        return False
    return True

filtered = [r for r in reports if keep(r)]
located = [r for r in filtered if has_valid_coordinates(r)]

m1, m2, m3 = st.columns(3)
m1.metric("Reports (filtered)", len(filtered))
m2.metric("With valid coordinates", len(located))
m3.metric("Without coordinates", len(filtered) - len(located))

fmap = build_damage_map(filtered)
st_folium(fmap, use_container_width=True, height=560)

section_heading("Map legend", "pin")
st.markdown(
    "".join(class_label(name) for name in CATEGORY_COLORS),
    unsafe_allow_html=True,
)

st.caption(
    "Only reports with **real latitude/longitude** are plotted. Locations marked **approximate** were entered "
    "manually and are **not verified GPS**. Nothing is fabricated."
)

if not located:
    st.info("No located reports match your filters. Manual location entry is available on **Detect Road Damage** when saving a report.")
