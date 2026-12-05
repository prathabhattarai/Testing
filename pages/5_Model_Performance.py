"""Page 5 — Model Performance. Reads real training/evaluation artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from src.database import init_db, list_experiments, record_experiment
from src.detection import get_model_status
from src.evaluation import evaluate_model, export_training_curves, load_evaluation_metrics
from src.training import load_training_results
from src.ui import (
    DAMAGE_CLASS_COLORS,
    PLOTLY_LAYOUT,
    apply_theme,
    hero,
    metric_card,
    section_heading,
)
from src.utils import read_json

apply_theme()
init_db()

hero(
    "Model performance",
    "Real metrics from training & evaluation artifacts — nothing invented",
    icon="analytics",
)

model = get_model_status()
training = load_training_results()
dataset_stats = read_json(config.DATA_SPLITS_DIR / "dataset_stats.json", default=None)
eval_metrics = load_evaluation_metrics(config.EVALUATIONS_DIR / "model_eval")

# ---------------- model info --------------------------------------------
section_heading("Model information", "cpu")
i1, i2, i3, i4 = st.columns(4)
metric_card("Architecture", "YOLO11n", col=i1)
metric_card("Framework", "Ultralytics + PyTorch", col=i2)
status_label = (
    "Trained" if model["trained_model_present"]
    else "Invalid checkpoint" if model.get("checkpoint_exists")
    else "Not trained"
)
metric_card("Status", status_label, col=i3)
metric_card("Weights", Path(model["trained_model_path"]).name if model.get("checkpoint_exists") else "—", col=i4)

c1, c2 = st.columns(2)
with c1:
    st.write(f"**Base model:** `{config.YOLO_BASE_MODEL}` (COCO-pretrained starting point)")
    st.write(f"**Trained model path:** `{model['trained_model_path']}`")
    st.write(f"**Classes ({len(config.DAMAGE_CLASSES)}):** {', '.join(config.DAMAGE_CLASSES)}")
with c2:
    if model["trained_model_present"]:
        st.markdown('<span class="rg-badge rg-badge-green">● trained road-damage model</span>', unsafe_allow_html=True)
    elif model.get("checkpoint_exists"):
        st.error(
            "The configured checkpoint failed verification and is not safe to use for road-damage inference. "
            f"{model.get('validation_error') or ''}"
        )
    else:
        st.markdown('<span class="rg-badge rg-badge-amber">● setup required — no best.pt</span>', unsafe_allow_html=True)
    st.caption("A COCO-pretrained baseline is NOT a road-damage-trained model. Metrics below come only from real runs.")

if training:
    st.markdown("#### Training record")
    t = {k: training.get(k) for k in ["device", "epochs", "imgsz", "batch_size", "learning_rate", "base_model", "save_dir"]}
    st.json(t)
    fm = training.get("final_metrics") or {}
    if fm:
        st.markdown("**Final training metrics (recorded by Ultralytics):**")
        st.json(fm)

# ---------------- run evaluation ----------------------------------------
st.divider()
section_heading("Run evaluation on real test split", "check")
if model["trained_model_present"] and config.DATA_YAML_PATH.exists():
    if st.button("Evaluate trained model on test set", type="primary"):
        with st.spinner("Running Ultralytics validation on the test split…"):
            try:
                metrics = evaluate_model(split="test", output_dir=config.EVALUATIONS_DIR / "model_eval")
                record_experiment(
                    name="model_eval", model_type="YOLO11n", model_path=model["trained_model_path"],
                    dataset=str(config.DATA_YAML_PATH), precision=metrics["precision"], recall=metrics["recall"],
                    f1_score=metrics["f1_score"], map50=metrics["mAP50"], map50_95=metrics["mAP50_95"],
                    inference_time_ms=metrics["inference_time_ms"], artifacts_dir=str(config.EVALUATIONS_DIR / "model_eval"),
                )
                st.success("Evaluation complete; metrics saved.")
                eval_metrics = metrics
            except Exception as exc:  # noqa: BLE001
                st.error(f"Evaluation failed: {exc}")
else:
    st.info("Evaluation requires a trained `best.pt` **and** a prepared `data/splits/data.yaml`. Train the model first.")

# ---------------- metrics -----------------------------------------------
st.divider()
section_heading("Evaluation metrics", "chart")
if eval_metrics:
    def fmt(v):
        return "—" if v is None else f"{v:.4f}"
    m = st.columns(6)
    metric_card("Precision", fmt(eval_metrics.get("precision")), col=m[0])
    metric_card("Recall", fmt(eval_metrics.get("recall")), col=m[1])
    metric_card("F1-score", fmt(eval_metrics.get("f1_score")), col=m[2])
    metric_card("mAP@0.50", fmt(eval_metrics.get("mAP50")), col=m[3])
    metric_card("mAP@0.50:0.95", fmt(eval_metrics.get("mAP50_95")), col=m[4])
    metric_card("Inference (ms)", "—" if eval_metrics.get("inference_time_ms") is None else f"{eval_metrics['inference_time_ms']:.1f}", col=m[5])

    per_class = eval_metrics.get("per_class") or []
    if per_class:
        st.markdown("#### Per-class performance")
        st.dataframe(pd.DataFrame(per_class), use_container_width=True, hide_index=True)

    # confusion matrix
    cm_png = config.EVALUATIONS_DIR / "model_eval" / "confusion_matrix.png"
    cm_ultra = Path(eval_metrics.get("ultralytics_output_dir", "")) / "confusion_matrix.png"
    st.markdown("#### Confusion matrix")
    if cm_png.exists():
        st.image(str(cm_png), use_container_width=True)
    elif cm_ultra.exists():
        st.image(str(cm_ultra), use_container_width=True)
    elif eval_metrics.get("confusion_matrix"):
        st.dataframe(pd.DataFrame(eval_metrics["confusion_matrix"]), use_container_width=True)
    else:
        st.info("No confusion matrix available.")
else:
    st.info("No evaluation metrics yet. Click **Evaluate trained model on test set** or run `python evaluate.py`.")

# ---------------- training curves ---------------------------------------
st.divider()
section_heading("Training & validation loss curves", "chart")
results_csv = None
if training and training.get("results_csv"):
    results_csv = Path(training["results_csv"])
elif (config.TRAINED_MODELS_DIR / "runs" / "roadguard_yolo11n" / "results.csv").exists():
    results_csv = config.TRAINED_MODELS_DIR / "runs" / "roadguard_yolo11n" / "results.csv"

curves_png = config.EVALUATIONS_DIR / "training_curves" / "training_curves.png"
if results_csv and results_csv.exists():
    info = export_training_curves(results_csv, config.EVALUATIONS_DIR / "training_curves")
    if curves_png.exists():
        st.image(str(curves_png), use_container_width=True)
    else:
        st.info("Could not render curves.")
elif curves_png.exists():
    st.image(str(curves_png), use_container_width=True)
else:
    st.info("No `results.csv` from training yet. Train the model to generate loss curves.")

# ---------------- dataset stats -----------------------------------------
st.divider()
section_heading("Dataset statistics", "reports")
if dataset_stats:
    d1, d2 = st.columns(2)
    with d1:
        st.write(f"**Source:** {dataset_stats.get('source_root')}")
        st.write(f"**Total images (with target annotations):** {dataset_stats.get('total_images')}")
        st.write(f"**Splits:** {dataset_stats.get('splits')}")
    with d2:
        st.write(f"**Skipped (no target boxes):** {dataset_stats.get('skipped_images_without_target_boxes')}")
        st.write(f"**Seed:** {dataset_stats.get('seed')}")
    cd = dataset_stats.get("class_distribution_total", {})
    if cd:
        df = pd.DataFrame({"class": list(cd.keys()), "count": list(cd.values())})
        fig = px.bar(
            df, x="class", y="count", title="Class distribution (all splits)",
            color="class", color_discrete_map=DAMAGE_CLASS_COLORS,
        )
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    # per-split
    per_split = dataset_stats.get("class_distribution_per_split", {})
    if per_split:
        rows = []
        for split, counts in per_split.items():
            for k, v in counts.items():
                rows.append({"split": split, "class": k, "count": v})
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
else:
    st.info("No `dataset_stats.json` yet. Run `python convert_dataset.py …` to prepare data.")

# ---------------- compare baseline vs Nepal fine-tuned -------------------
st.divider()
section_heading("Compare models", "analytics")
st.caption(
    "Compare a **public-dataset baseline** model with a **public + Nepal-local fine-tuned** model. "
    "Both must have *real* evaluation results; missing metrics are shown as “—”."
)
experiments = list_experiments()
exp_names = [e["name"] for e in experiments]

def experiment_to_metrics(name):
    for e in experiments:
        if e["name"] == name:
            return e
    return None

if len(experiments) >= 1:
    cA, cB = st.columns(2)
    default_a = exp_names[0]
    with cA:
        sel_a = st.selectbox("Model A (e.g. public baseline)", exp_names, index=0, key="cmp_a")
    with cB:
        sel_b = st.selectbox("Model B (e.g. + Nepal fine-tuned)", exp_names, index=len(exp_names)-1 if len(exp_names) > 1 else 0, key="cmp_b")
    a = experiment_to_metrics(sel_a); b = experiment_to_metrics(sel_b)
    fields = [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1_score"),
              ("mAP@0.50", "map50"), ("mAP@0.50:0.95", "map50_95"), ("Inference ms", "inference_time_ms")]
    rows = []
    for label, key in fields:
        rows.append({
            "Metric": label,
            f"A · {sel_a}": "—" if not a or a.get(key) is None else round(a[key], 4),
            f"B · {sel_b}": "—" if not b or b.get(key) is None else round(b[key], 4),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
else:
    st.info(
        "No recorded experiments yet. Run evaluation (above) or `python evaluate.py --record`. "
        "A Nepal-local comparison requires you to fine-tune on your **own collected + annotated Nepal data** "
        "(see docs) and record a second experiment — results are never invented."
    )

# ---------------- example predictions -----------------------------------
st.divider()
section_heading("Example predictions", "image")
pred_dir = config.ANNOTATED_IMAGES_DIR
examples = sorted([p for p in pred_dir.glob("*.png")] + [p for p in pred_dir.glob("*.jpg")])[:6] if pred_dir.exists() else []
ultra = Path(eval_metrics.get("ultralytics_output_dir", "")) if eval_metrics else None
if ultra and ultra.exists():
    examples = (sorted(ultra.rglob("*.jpg")) + sorted(ultra.rglob("*.png")))[:6] or examples
if examples:
    cols = st.columns(min(3, len(examples)))
    for i, img in enumerate(examples):
        cols[i % len(cols)].image(str(img), use_container_width=True, caption=img.name)
else:
    st.info("No example predictions saved yet. Run detection or evaluation to generate annotated images.")
