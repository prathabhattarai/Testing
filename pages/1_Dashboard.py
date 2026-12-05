"""Page 1 — Dashboard. All statistics come from the real SQLite database."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from src.database import get_statistics, init_db, list_reports
from src.detection import get_model_status
from src.evaluation import load_evaluation_metrics
from src.ui import (
    DAMAGE_CLASS_COLORS,
    PLOTLY_LAYOUT,
    apply_theme,
    hero,
    metric_card,
    section_heading,
)

apply_theme()
init_db()

hero("RoadGuard overview", "Live road-damage reporting analytics from the RoadGuard AI database", icon="dashboard")

stats = get_statistics()
model = get_model_status()
evaluation = load_evaluation_metrics(config.EVALUATIONS_DIR / "model_eval")

# ---- headline metrics ---------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
metric_card("Total reports", f"{stats['total_reports']}", col=c1)
metric_card("Damage detected", f"{stats['total_detections']}", col=c2)
metric_card("Pothole detections", f"{stats['total_potholes']}", col=c3)
map50 = evaluation.get("mAP50") if evaluation else None
metric_card(
    "Model mAP@0.50",
    f"{map50:.1%}" if map50 is not None else "Not evaluated",
    "Latest recorded test evaluation" if map50 is not None else "No evaluation metrics recorded",
    col=c4,
)

# ---- model status -------------------------------------------------------
section_heading("Model status", "cpu")
status_col1, status_col2 = st.columns([3, 1])
with status_col1:
    if model["trained_model_present"]:
        st.markdown(f'<span class="rg-badge rg-badge-green">● {model["status"]}</span>', unsafe_allow_html=True)
        st.caption(f"Weights: `{model['trained_model_path']}`")
    elif model.get("checkpoint_exists"):
        st.error(
            "The configured checkpoint failed verification and will not be used. "
            f"{model.get('validation_error') or ''}"
        )
    else:
        st.markdown('<span class="rg-badge rg-badge-amber">● Setup required</span>', unsafe_allow_html=True)
        st.warning(
            "No trained road-damage model found. The app still runs, but inference uses a clearly-labelled "
            "**COCO-pretrained baseline** (not road-damage trained) until you train `models/trained/best.pt`. "
            "See **Model Performance** / README. No fake predictions are ever shown.",
        )
with status_col2:
    metric_card("Total detections", f"{stats['total_detections']}")

st.divider()

# ---- charts -------------------------------------------------------------
left, right = st.columns(2)
with left:
    section_heading("Damage distribution", "chart")
    dist = stats["distribution"]
    if dist:
        df = pd.DataFrame({"Damage type": list(dist.keys()), "Count": list(dist.values())})
        fig = px.pie(
            df, names="Damage type", values="Count", hole=0.48,
            color="Damage type", color_discrete_map=DAMAGE_CLASS_COLORS,
        )
        fig.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No detections recorded yet. Submit a road image on **Detect Road Damage**.")
with right:
    section_heading("Reports over time", "chart")
    rot = stats["reports_over_time"]
    if rot:
        df = pd.DataFrame(rot).rename(columns={"day": "Date", "n": "Reports"})
        fig = px.area(df, x="Date", y="Reports", markers=True)
        fig.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No reports yet.")

# ---- damage type statistics --------------------------------------------
section_heading("Damage type statistics", "analytics")
per_class = stats["per_class"]
if stats["total_detections"] > 0:
    df = pd.DataFrame({"Damage type": list(per_class.keys()), "Count": list(per_class.values())})
    fig = px.bar(
        df, x="Damage type", y="Count", color="Damage type",
        color_discrete_map=DAMAGE_CLASS_COLORS,
    )
    fig.update_layout(**PLOTLY_LAYOUT, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df, use_container_width=True, hide_index=True)
else:
    st.info("No damage statistics yet.")

# ---- most reported locations -------------------------------------------
section_heading("Most reported locations", "pin")
mrl = stats["most_reported_locations"]
if mrl:
    st.dataframe(pd.DataFrame(mrl).rename(columns={"n": "Reports"}), use_container_width=True, hide_index=True)
    st.caption("Only real latitude/longitude values entered by users are shown. No coordinates are invented.")
else:
    st.info("No located reports yet. Latitude/longitude are optional; nothing is fabricated.")

# ---- recent reports -----------------------------------------------------
section_heading("Recent reports", "clock")
recent = list_reports()[:10]
if recent:
    cols = ["report_id", "timestamp", "detection_category", "confidence", "num_detections",
            "latitude", "longitude", "review_status", "model_name"]
    df = pd.DataFrame(recent)[[c for c in cols if c in pd.DataFrame(recent).columns]]
    st.dataframe(df, use_container_width=True, hide_index=True)
else:
    st.info("No reports yet.")
