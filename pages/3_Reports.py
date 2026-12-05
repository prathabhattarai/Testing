"""Page 3 — Reports Management."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

import config
from src.database import (
    REVIEW_STATUSES, delete_report, export_reports_csv, get_report, init_db,
    list_results_for_report, search_reports, update_report,
)
from src.ui import apply_theme, class_label, hero, section_heading

apply_theme()
init_db()

hero(
    "Reports management",
    "Search, filter, review, update, delete, and export submitted road-damage reports",
    icon="reports",
)

# ---- filters ------------------------------------------------------------
f1, f2, f3, f4, f5 = st.columns([2, 1.4, 1.4, 1.3, 1.3])
query = f1.text_input("Search", placeholder="report id, notes, category, image...")
damage_options = ["All"] + config.DAMAGE_CLASSES + ["No damage"]
damage_type = f2.selectbox("Damage type", damage_options)
review_options = ["All"] + REVIEW_STATUSES
review_status = f3.selectbox("Review status", review_options)
date_from = f4.date_input("From date", value=None)
date_to = f5.date_input("To date", value=None)

reports = search_reports(
    query=query or None,
    damage_type=None if damage_type == "All" else damage_type,
    review_status=None if review_status == "All" else review_status,
    date_from=date_from.isoformat() if isinstance(date_from, dt.date) else None,
    date_to=date_to.isoformat() if isinstance(date_to, dt.date) else None,
)

st.caption(f"{len(reports)} report(s) match")
st.markdown(
    "".join(class_label(name) for name in config.DAMAGE_CLASSES),
    unsafe_allow_html=True,
)

# ---- export -------------------------------------------------------------
fname, csv_bytes = export_reports_csv(reports)
st.download_button("Export filtered reports as CSV", csv_bytes, file_name=fname, mime="text/csv")

st.divider()

# ---- table --------------------------------------------------------------
TABLE_COLS = ["report_id", "timestamp", "detection_category", "confidence", "num_detections",
              "latitude", "longitude", "location_source", "location_approximate", "review_status",
              "model_name", "original_image_path", "annotated_image_path"]

if reports:
    df = pd.DataFrame(reports)
    show = df[[c for c in TABLE_COLS if c in df.columns]].copy()
    if "confidence" in show:
        show["confidence"] = show["confidence"].map(lambda v: "" if v is None else f"{v:.3f}")
    st.dataframe(show, use_container_width=True, hide_index=True)

    # ---- individual report detail + actions ----------------------------
    section_heading("View individual report", "search")
    ids = [int(r["report_id"]) for r in reports]
    selected = st.selectbox("Select report ID", ids)
    report = get_report(selected)
    if report:
        dcol, icol = st.columns([2, 2])
        with icol:
            img_ref = report.get("annotated_image_path") or report.get("original_image_path")
            shown = False
            if img_ref:
                from src.utils import read_json  # noqa
                p = (config.PROJECT_ROOT / img_ref) if not img_ref.startswith("/") else __import__("pathlib").Path(img_ref)
                if p.exists():
                    st.image(str(p), caption="Stored image", use_container_width=True)
                    shown = True
            if not shown:
                st.info("No stored image available for this report.")
        with dcol:
            st.markdown("#### Details")
            for key in ["report_id", "report_uuid", "timestamp", "detection_category", "confidence",
                        "num_detections", "latitude", "longitude", "location_source", "location_approximate",
                        "review_status", "model_name", "notes", "original_image_path", "annotated_image_path"]:
                if key == "detection_category" and report.get(key) in config.DAMAGE_CLASSES:
                    st.markdown(f"**{key}:** {class_label(report[key])}", unsafe_allow_html=True)
                    continue
                st.write(f"**{key}:** {report.get(key)}")
            bbox = {k: report.get(k) for k in ["bbox_x_min", "bbox_y_min", "bbox_x_max", "bbox_y_max"]}
            st.write("**Bounding box (primary):**", bbox)

            st.markdown("#### Individual detections")
            results = list_results_for_report(selected)
            if results:
                st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
            else:
                st.info("No per-object detections recorded for this report.")

        st.markdown("#### Update review status")
        cur_status = report.get("review_status", REVIEW_STATUSES[0])
        new_status = st.selectbox("Review status", REVIEW_STATUSES, index=REVIEW_STATUSES.index(cur_status) if cur_status in REVIEW_STATUSES else 0, key="status_sel")
        if st.button("Update status", key="update_status"):
            update_report(selected, review_status=new_status)
            st.success(f"Report {selected} → {new_status}")
            st.rerun()

        st.markdown("#### Delete report")
        confirm = st.checkbox("I confirm I want to permanently delete this report", key="confirm_delete")
        if st.button("Delete report", type="secondary", disabled=not confirm):
            if delete_report(selected):
                st.success(f"Report {selected} deleted.")
                st.rerun()
            else:
                st.error("Report not found.")
else:
    st.info("No reports match your filters yet. Submit road images on **Detect Road Damage**.")
