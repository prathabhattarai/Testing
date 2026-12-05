"""Page 2 — Detect Road Damage. Real YOLO11 inference on uploaded images.

Results are kept in ``st.session_state`` so they survive Streamlit reruns.
This matters for the "Save report" form: submitting a form triggers a rerun
where the "Run detection" button is no longer pressed. Without persistence the
save handler would never execute.
"""

from __future__ import annotations

import hashlib
import io
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import config
from src.database import create_report, init_db
from src.detection import ModelNotAvailableError, RoadDamageDetector, get_model_status
from src.preprocessing import validate_uploaded_bytes
from src.ui import (
    DAMAGE_CLASS_COLORS,
    PLOTLY_LAYOUT,
    apply_theme,
    class_label,
    hero,
    metric_card,
    section_heading,
)

apply_theme()
init_db()
config.ensure_directories()

hero("Detect road damage", "Upload a road photograph and run actual YOLO11 inference", icon="image")

# ---- model status -------------------------------------------------------
model_status = get_model_status()
if model_status["trained_model_present"]:
    st.markdown('<span class="rg-badge rg-badge-green">● Trained road-damage model ready</span>', unsafe_allow_html=True)
    st.caption(f"Verified checkpoint: `{model_status['trained_model_path']}`")
elif model_status.get("checkpoint_exists"):
    st.error(
        "The configured checkpoint is present but failed road-damage model verification. "
        f"{model_status.get('validation_error') or 'Inference is disabled until valid trained weights are installed.'}"
    )
else:
    st.markdown('<span class="rg-badge rg-badge-amber">● No trained model — COCO baseline in use</span>', unsafe_allow_html=True)
    st.warning(
        "No `models/trained/best.pt` found. Inference will run with a **COCO-pretrained YOLO11n baseline**, "
        "which is **not trained on road damage** and may miss potholes/cracks. Train the model first for reliable "
        "results (see README). **No fake predictions are generated.**",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _upload_signature(data: bytes, filename: str) -> str:
    """Stable fingerprint so a stored result is only shown for its own image."""
    return hashlib.sha256(data).hexdigest()[:16] + ":" + filename


def _render_result(state: dict) -> None:
    """Render a stored prediction + the save-report form (works across reruns)."""
    result = state["result"]
    annotated_name = Path(state["annotated_path"]).name
    is_trained = bool(state.get("is_trained", False))

    section_heading("Detection results", "check")
    m1, m2, m3, m4 = st.columns(4)
    metric_card("Detections", f"{result.num_detections}", col=m1)
    metric_card("Inference time", f"{result.inference_time_ms:.0f} ms", col=m2)
    metric_card("Total time", f"{state['total_ms']:.0f} ms", col=m3)
    best_conf = max([d.confidence for d in result.detections], default=None)
    metric_card("Max confidence", f"{best_conf:.2f}" if best_conf is not None else "—", col=m4)

    st.caption(f"Model: `{result.model_name}` · {state['model_kind']}")

    img_col, _ = st.columns([2, 1])
    with img_col:
        st.markdown("#### Annotated output")
        st.image(result.annotated_image, use_container_width=True)

    if result.num_detections == 0:
        st.info("No road damage detected in this image at the current confidence threshold.")
    else:
        st.markdown("#### Detected damage categories")
        cats: dict[str, int] = {}
        for d in result.detections:
            cats[d.class_name] = cats.get(d.class_name, 0) + 1
        chip_cols = st.columns(max(1, len(cats)))
        for col, (name, n) in zip(chip_cols, cats.items()):
            col.markdown(
                f'<div class="rg-card">{class_label(name)}<br>'
                f'<span style="font-size:1.4rem">{n}</span></div>',
                unsafe_allow_html=True,
            )

        rows = [{
            "Damage category": d.class_name, "Class ID": d.class_id,
            "Confidence": round(d.confidence, 4),
            "x_min": round(d.bbox[0], 1), "y_min": round(d.bbox[1], 1),
            "x_max": round(d.bbox[2], 1), "y_max": round(d.bbox[3], 1),
        } for d in result.detections]
        st.dataframe(rows, use_container_width=True, hide_index=True)

        import plotly.express as px
        df = pd.DataFrame(rows)
        fig = px.bar(
            df, x="Damage category", color="Damage category", title="Detections in this image",
            color_discrete_map=DAMAGE_CLASS_COLORS,
        )
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # download annotated image
    buf = io.BytesIO()
    Image.fromarray(result.annotated_image).save(buf, format="PNG")
    st.download_button(
        "Download annotated image", buf.getvalue(),
        file_name=annotated_name, mime="image/png", use_container_width=True,
    )

    # ---- save report ------------------------------------------------------
    section_heading("Save report", "reports")
    if not is_trained:
        st.warning(
            "Reports can only be saved from the **trained road-damage model**. "
            "The COCO baseline's outputs are not road-damage predictions and must not pollute the database. "
            "Train and place `models/trained/best.pt` first.",
        )
    with st.form("save_report_form"):
        st.caption(
            "Location is optional. **No GPS coordinates are invented.** "
            "Manual entries are marked approximate."
        )
        lc1, lc2 = st.columns(2)
        lat = lc1.number_input(
            "Latitude (optional)", value=None, format="%.6f",
            min_value=-90.0, max_value=90.0,
        )
        lon = lc2.number_input(
            "Longitude (optional)", value=None, format="%.6f",
            min_value=-180.0, max_value=180.0,
        )
        location_source = st.selectbox("Location source", ["unknown", "manual", "gps"], index=0)
        location_approximate = st.checkbox(
            "Approximate location (not verified GPS)", value=(location_source != "gps")
        )
        notes = st.text_area("Notes (optional)", max_chars=500)
        save = st.form_submit_button(
            "Save report to database", type="primary", disabled=not is_trained,
        )

    if save and not is_trained:
        st.error("Saving is disabled while using the untrained COCO baseline.")
    elif save:
        dets = result.detections_as_dicts()
        if result.num_detections > 0:
            primary = max(dets, key=lambda d: d["confidence"])
            category = primary["class_name"]
            confidence = primary["confidence"]
            bbox = primary["bbox"]
        else:
            category = "No damage"
            confidence = None
            bbox = None
        try:
            rid = create_report(
                original_image_path=state["original_path"],
                annotated_image_path=state["annotated_path"],
                detection_category=category,
                confidence=confidence,
                bbox=bbox,
                num_detections=result.num_detections,
                latitude=lat,
                longitude=lon,
                location_source=location_source,
                location_approximate=location_approximate,
                model_name=result.model_name,
                notes=notes or None,
                detections=dets,
            )
            st.success(
                f"Report saved. Report ID **{rid}**. "
                "View it in **Reports Management** and on the **Interactive Damage Map**."
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to save report: {exc}")


# ---------------------------------------------------------------------------
# Upload + inference
# ---------------------------------------------------------------------------
with st.expander("Inference settings", expanded=False):
    conf = st.slider("Confidence threshold", 0.001, 0.95, float(config.DEFAULT_CONFIDENCE), 0.005)
    iou = st.slider("IoU threshold (NMS)", 0.1, 0.95, float(config.DEFAULT_IOU), 0.05)
    device = st.selectbox("Device", ["auto", "cpu", "0"], index=0)
    st.caption("Lower confidence thresholds increase recall but can add false positives. Scores remain visible in the results table.")

uploaded = st.file_uploader(
    "Upload a road image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"],
    help="Original images are never modified; a processed copy is saved separately.",
)

if uploaded is not None:
    raw = uploaded.getvalue()
    validation = validate_uploaded_bytes(raw, uploaded.name)
    if not validation.ok:
        st.error(f"Invalid image: {validation.message}")
        st.stop()

    signature = _upload_signature(raw, uploaded.name)

    preview_col, info_col = st.columns([2, 1])
    with preview_col:
        st.markdown("#### Uploaded preview")
        st.image(raw, caption=uploaded.name, use_container_width=True)
    with info_col:
        st.markdown("#### Image info")
        st.write(f"**File:** {uploaded.name}")
        st.write(f"**Size:** {len(raw)/1024:.1f} KB")
        st.write(f"**Dimensions:** {validation.width}×{validation.height}")
        st.write(f"**Type:** {Path(uploaded.name).suffix.lower()}")

    st.divider()
    run = st.button(
        "Run AI detection",
        type="primary",
        use_container_width=True,
        disabled=bool(model_status.get("checkpoint_exists") and not model_status["trained_model_present"]),
    )

    if run:
        try:
            with st.spinner("Running YOLO11 inference…"):
                detector = RoadDamageDetector(confidence=conf, iou=iou, device=device)
                # Persist the original exactly as uploaded (separate from outputs).
                safe_name = f"{uuid.uuid4().hex}_{Path(uploaded.name).name}"
                original_path = config.UPLOADS_DIR / safe_name
                original_path.write_bytes(raw)

                t0 = time.perf_counter()
                annotated_name = f"{Path(safe_name).stem}_annotated.png"
                annotated_path = config.ANNOTATED_IMAGES_DIR / annotated_name
                result = detector.predict_uploaded_bytes(
                    raw, uploaded.name, save_annotated_to=annotated_path
                )
                total_ms = (time.perf_counter() - t0) * 1000.0
        except ModelNotAvailableError as exc:
            st.error(f"Model not available: {exc}")
            st.stop()
        except ValueError as exc:
            st.error(f"Could not process image: {exc}")
            st.stop()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Inference failed: {exc}")
            st.stop()

        st.session_state["last_result_state"] = {
            "result": result,
            "original_path": str(original_path),
            "annotated_path": str(annotated_path),
            "model_kind": detector.model_kind,
            "is_trained": bool(getattr(detector, "is_trained_road_damage_model", False)),
            "total_ms": total_ms,
            "signature": signature,
        }

    # Show a result only if it belongs to the image currently on screen.
    state = st.session_state.get("last_result_state")
    if state and state.get("signature") == signature:
        _render_result(state)
    elif state:
        st.info("A previous result is stored. Click **Run AI detection** to analyse this new image.")
elif "last_result_state" in st.session_state:
    state = st.session_state["last_result_state"]
    st.info("Showing your last detection. Upload a new image to run again.")
    _render_result(state)
