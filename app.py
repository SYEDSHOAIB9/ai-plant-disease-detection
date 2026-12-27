import base64
import glob
import hashlib
import io
import json
import os
import random
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
from PIL import Image

from gradcam import (
    build_grad_model,
    create_hotspot_view,
    make_heatmap_rgb,
    overlay_gradcam,
    predict_and_gradcam,
)
from preprocess import assess_image_quality, preprocess_with_stages
from remedies import get_all_classes_df, get_remedy

MODEL_PATH = os.path.join("models", "plant_disease_mobilenetv2.keras")
CLASSES_PATH = os.path.join("models", "class_names.json")
METRICS_PATH = os.path.join("models", "metrics_summary.json")
BENCH_PATH = os.path.join("models", "benchmark.json")
CM_PATH = os.path.join("models", "confusion_matrix.png")
CURVES_PATH = os.path.join("models", "training_curves.png")
DATASET_DIR = "dataset"

st.set_page_config(
    page_title="LeafGuard AI — Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean Botanical UI CSS (explicit high-contrast colors on light cards)
st.markdown(
    "\n".join(line.strip() for line in """
    <style>
    .hero-box {
        background: linear-gradient(125deg, #064e3b 0%, #047857 55%, #0d9488 100%);
        padding: 1.5rem 2rem;
        border-radius: 18px;
        color: #ffffff;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 28px rgba(6, 78, 59, 0.22);
    }
    .hero-title {
        font-size: 1.95rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-sub {
        font-size: 0.98rem;
        opacity: 0.92;
        margin: 0.35rem 0 0 0;
        color: #ecfdf5;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.8rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.30);
        padding: 0.24rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #ffffff;
    }
    .info-card {
        background: #ffffff;
        border: 1px solid #d1fae5;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        color: #0f172a;
        margin-bottom: 0.8rem;
    }
    .card-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .card-val {
        font-size: 1.32rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.2;
    }
    .card-sub {
        font-size: 0.82rem;
        color: #475569;
        margin-top: 0.2rem;
        font-style: italic;
    }
    .status-pill {
        display: inline-block;
        padding: 0.22rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-top: 0.35rem;
    }
    .sev-none { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .sev-moderate { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
    .sev-high { background: #ffedd5; color: #9a3412; border: 1px solid #fdba74; }
    .sev-critical { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
    .step-ribbon {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 14px;
        padding: 0.85rem 1rem;
        margin: 0.6rem 0 1rem 0;
    }
    .step-node {
        flex: 1 1 120px;
        background: #ffffff;
        border: 1px solid #a7f3d0;
        border-radius: 10px;
        padding: 0.5rem 0.65rem;
        text-align: center;
        color: #0f172a;
        box-shadow: 0 2px 6px rgba(6, 78, 59, 0.06);
    }
    .step-num {
        font-size: 0.7rem;
        font-weight: 700;
        color: #059669;
        text-transform: uppercase;
    }
    .step-title {
        font-size: 0.86rem;
        font-weight: 700;
        color: #0f172a;
    }
    .step-time {
        font-size: 0.74rem;
        color: #475569;
        margin-top: 0.1rem;
    }
    .step-arrow {
        font-size: 1.15rem;
        color: #059669;
        font-weight: 800;
    }
    .rem-box {
        background: #f8fafc;
        border-left: 4px solid #059669;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        color: #1e293b;
        margin-bottom: 0.6rem;
    }
    </style>
    """.splitlines()),
    unsafe_allow_html=True,
)


def clean_html(raw: str) -> str:
    return "\n".join(line.strip() for line in raw.splitlines())


def np_to_b64(rgb_img: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(".png", bgr)
    return base64.b64encode(buf).decode("utf-8")


@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASSES_PATH):
        return None, None, None, None
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)
    grad_model, conv_name = build_grad_model(model)
    return model, grad_model, conv_name, class_names


def find_local_sample(selected_class: str | None = None) -> tuple[str | None, bytes | None]:
    if not os.path.isdir(DATASET_DIR):
        return None, None
    folders = [d for d in sorted(os.listdir(DATASET_DIR)) if os.path.isdir(os.path.join(DATASET_DIR, d))]
    if not folders:
        return None, None
    target = selected_class if (selected_class and selected_class in folders) else random.choice(folders)
    folder_path = os.path.join(DATASET_DIR, target)
    imgs = []
    for ext in ("*.jpg", "*.JPG", "*.jpeg", "*.JPEG", "*.png", "*.PNG"):
        imgs.extend(glob.glob(os.path.join(folder_path, ext)))
    if not imgs:
        return None, None
    chosen = random.choice(imgs)
    with open(chosen, "rb") as f:
        return f"{target}/{os.path.basename(chosen)}", f.read()


def sev_badge_class(severity: str) -> str:
    s = severity.lower()
    if s == "none":
        return "sev-none"
    if s == "moderate":
        return "sev-moderate"
    if s == "high":
        return "sev-high"
    return "sev-critical"


def render_pipeline_ribbon(timings: dict, grad_layer: str | None):
    html = f"""
    <div class="step-ribbon">
      <div class="step-node">
        <div class="step-num">Step 1</div>
        <div class="step-title">Leaf Input</div>
        <div class="step-time">Quality checked</div>
      </div>
      <div class="step-arrow">&rarr;</div>
      <div class="step-node">
        <div class="step-num">Step 2</div>
        <div class="step-title">OpenCV Prep</div>
        <div class="step-time">224x224 &bull; {timings['prep_ms']:.0f} ms</div>
      </div>
      <div class="step-arrow">&rarr;</div>
      <div class="step-node">
        <div class="step-num">Step 3</div>
        <div class="step-title">MobileNetV2</div>
        <div class="step-time">CNN + Grad-CAM</div>
      </div>
      <div class="step-arrow">&rarr;</div>
      <div class="step-node">
        <div class="step-num">Step 4</div>
        <div class="step-title">Softmax + XAI</div>
        <div class="step-time">{grad_layer or 'out_relu'} &bull; {timings['infer_ms']:.0f} ms</div>
      </div>
      <div class="step-arrow">&rarr;</div>
      <div class="step-node">
        <div class="step-num">Step 5</div>
        <div class="step-title">Diagnosis</div>
        <div class="step-time">Total {timings['total_ms']:.0f} ms</div>
      </div>
    </div>
    """
    st.markdown(clean_html(html), unsafe_allow_html=True)


def build_html_report(remedy: dict, best_conf: float, focus_pct: float, orig_b64: str, cam_b64: str, ts: str) -> str:
    prev_li = "".join(f"<li>{x}</li>" for x in remedy["preventive"])
    org_li = "".join(f"<li>{x}</li>" for x in remedy["organic"])
    cur_li = "".join(f"<li>{x}</li>" for x in remedy["curative"])
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Plant Disease Report</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:820px;margin:24px auto;padding:0 18px;color:#0f172a;}}
.hdr{{background:#064e3b;color:#fff;padding:18px 22px;border-radius:12px;}}
.grid{{display:flex;gap:16px;margin:18px 0;}}
.grid div{{flex:1;text-align:center;border:1px solid #cbd5e1;padding:10px;border-radius:10px;}}
img{{max-width:100%;border-radius:8px;}}
.metrics{{display:flex;gap:12px;margin:14px 0;}}
.m{{flex:1;background:#f0fdf4;border:1px solid #bbf7d0;padding:12px;border-radius:10px;}}
h3{{color:#065f46;margin-bottom:6px;}}
</style></head><body>
<div class="hdr"><h2 style="margin:0;">AI-Based Plant Disease Detection Report</h2>
<div style="font-size:13px;opacity:0.9;">Generated: {ts} &bull; Model: MobileNetV2 + Grad-CAM</div></div>
<div class="metrics">
<div class="m"><b>Crop</b><div>{remedy['crop']}</div></div>
<div class="m"><b>Condition</b><div>{remedy['disease']}</div></div>
<div class="m"><b>Confidence</b><div>{best_conf:.2f}%</div></div>
<div class="m"><b>Severity</b><div>{remedy['severity']}</div></div>
<div class="m"><b>Focus Area</b><div>{focus_pct:.1f}%</div></div>
</div>
<p><b>Pathogen:</b> {remedy['pathogen']} (<i>{remedy['scientific']}</i>)</p>
<p><b>Key Symptoms:</b> {remedy['symptoms']}</p>
<div class="grid">
<div><img src="data:image/png;base64,{orig_b64}"><p><b>Preprocessed Leaf (224x224)</b></p></div>
<div><img src="data:image/png;base64,{cam_b64}"><p><b>Grad-CAM Focus Overlay</b></p></div>
</div>
<h3>Curative Remedies</h3><ul>{cur_li}</ul>
<h3>Organic & Bio-Control</h3><ul>{org_li}</ul>
<h3>Preventive Measures</h3><ul>{prev_li}</ul>
<p style="font-size:12px;color:#64748b;margin-top:24px;">Note: Attention focus % reflects Grad-CAM CNN activation area rather than exact pixel segmentation. Consult a local agriculture officer for chemical dosing.</p>
</body></html>"""


def render_interactive_architecture_widget(num_classes: int, last_conv: str | None):
    html_widget = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      body {{
        margin: 0; font-family: 'Segoe UI', system-ui, sans-serif;
        background: transparent; color: #0f172a;
      }}
      .wrap {{
        background: linear-gradient(180deg, #f0fdf4 0%, #ffffff 100%);
        border: 1px solid #bbf7d0; border-radius: 16px; padding: 18px;
      }}
      .title {{
        font-size: 14px; font-weight: 700; color: #065f46;
        margin-bottom: 14px; display: flex; justify-content: space-between; align-items: center;
      }}
      .hint {{ font-size: 12px; font-weight: 500; color: #64748b; }}
      .flow {{
        display: flex; align-items: center; gap: 6px; overflow-x: auto; padding-bottom: 8px;
      }}
      .node {{
        flex: 1 0 112px; background: #ffffff; border: 2px solid #cbd5e1;
        border-radius: 12px; padding: 12px 8px; text-align: center;
        cursor: pointer; transition: all 0.2s ease;
        box-shadow: 0 3px 8px rgba(15, 23, 42, 0.05);
      }}
      .node:hover {{ transform: translateY(-3px); border-color: #10b981; }}
      .node.active {{
        border-color: #059669; background: #ecfdf5;
        box-shadow: 0 6px 16px rgba(5, 150, 105, 0.22);
      }}
      .icon {{ font-size: 22px; margin-bottom: 4px; }}
      .n-name {{ font-size: 12px; font-weight: 800; color: #0f172a; }}
      .n-shape {{ font-size: 10.5px; color: #047857; font-weight: 600; margin-top: 3px; }}
      .arr {{ color: #10b981; font-size: 20px; font-weight: 900; user-select: none; }}
      .detail {{
        margin-top: 14px; background: #ffffff; border-left: 5px solid #059669;
        border-radius: 10px; padding: 14px 16px;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06);
      }}
      .d-head {{ font-size: 15px; font-weight: 800; color: #064e3b; margin-bottom: 4px; }}
      .d-meta {{ font-size: 12px; color: #0d9488; font-weight: 700; margin-bottom: 6px; }}
      .d-desc {{ font-size: 13px; color: #334155; line-height: 1.48; margin: 0; }}
    </style>
    </head>
    <body>
      <div class="wrap">
        <div class="title">
          <span>Interactive System Pipeline</span>
          <span class="hint">Click any stage to inspect tensor shape &amp; role</span>
        </div>
        <div class="flow" id="flow"></div>
        <div class="detail" id="detail"></div>
      </div>
      <script>
        const stages = [
          {{
            icon: "📷", name: "Leaf Input", shape: "H x W x 3 RGB",
            meta: "Camera or Upload • PNG / JPG",
            desc: "Accepts any smartphone leaf photo or file upload. An automatic quality check measures brightness and Laplacian sharpness so blurry or dark photos get instant feedback."
          }},
          {{
            icon: "🧪", name: "OpenCV Prep", shape: "224 x 224 x 3",
            meta: "Resize • Gaussian Blur • [-1, 1]",
            desc: "Resizes cleanly to 224x224 pixels, applies gentle 3x3 Gaussian smoothing to reduce camera grain without erasing spot edges, and normalizes RGB values to [-1, 1] for MobileNetV2."
          }},
          {{
            icon: "🧠", name: "MobileNetV2", shape: "7 x 7 x 1280",
            meta: "Depthwise Separable CNN • Transfer Learning",
            desc: "Pre-trained on ImageNet and fine-tuned on PlantVillage leaves. Depthwise separable convolutions cut parameter count drastically while extracting color, texture, and necrotic lesion features."
          }},
          {{
            icon: "📊", name: "Dense + Softmax", shape: "{num_classes} Probabilities",
            meta: "GAP2D -> Dropout -> Dense(128) -> Softmax",
            desc: "Global Average Pooling compresses feature maps into a 1280-dim vector, passes through regularization (Dropout) and Dense(128), then Softmax outputs calibrated probabilities summing to 100%."
          }},
          {{
            icon: "🔥", name: "Grad-CAM XAI", shape: "7 x 7 -> 224 x 224",
            meta: "Layer: {last_conv or 'out_relu'} • Single-Pass Tape",
            desc: "Uses gradients flowing into the final convolutional layer for the winning class to generate a color heatmap highlighting the exact diseased spots driving the prediction."
          }},
          {{
            icon: "🌱", name: "Remedy Engine", shape: "JSON Knowledge Base",
            meta: "{num_classes} Classes • Curative / Organic / Preventive",
            desc: "Maps the top predicted label to structured farmer-friendly guidance: pathogen type, scientific name, severity badge, organic sprays, curative actions, and preventive measures."
          }}
        ];
        let activeIdx = 2;
        function render() {{
          const flow = document.getElementById("flow");
          flow.innerHTML = "";
          stages.forEach((s, i) => {{
            const div = document.createElement("div");
            div.className = "node" + (i === activeIdx ? " active" : "");
            div.innerHTML = `<div class="icon">${{s.icon}}</div><div class="n-name">${{s.name}}</div><div class="n-shape">${{s.shape}}</div>`;
            div.onclick = () => {{ activeIdx = i; render(); }};
            flow.appendChild(div);
            if (i < stages.length - 1) {{
              const arr = document.createElement("div");
              arr.className = "arr";
              arr.innerHTML = "&rarr;";
              flow.appendChild(arr);
            }}
          }});
          const cur = stages[activeIdx];
          document.getElementById("detail").innerHTML =
            `<div class="d-head">${{cur.icon}} ${{cur.name}}</div>` +
            `<div class="d-meta">${{cur.meta}} &bull; Output: ${{cur.shape}}</div>` +
            `<p class="d-desc">${{cur.desc}}</p>`;
        }}
        render();
      </script>
    </body>
    </html>
    """
    components.html(html_widget, height=275, scrolling=False)


# Session state defaults
if "scan_history" not in st.session_state:
    st.session_state["scan_history"] = []
if "sample_bytes" not in st.session_state:
    st.session_state["sample_bytes"] = None
if "sample_label" not in st.session_state:
    st.session_state["sample_label"] = None
if "analysis_cache" not in st.session_state:
    st.session_state["analysis_cache"] = {}

# Load artifacts once
model, grad_model, conv_name, class_names = load_artifacts()
num_classes = len(class_names) if class_names else 15

# Hero Header
st.markdown(
    clean_html(f"""
    <div class="hero-box">
      <div class="hero-title">🌿 AI-Based Plant Disease Detection</div>
      <div class="hero-sub">Instant leaf pathology diagnosis with interactive Grad-CAM explainability and crop-specific remedies.</div>
      <div class="badge-row">
        <span class="hero-pill">MobileNetV2 Transfer Learning</span>
        <span class="hero-pill">{num_classes} Disease &amp; Healthy Classes</span>
        <span class="hero-pill">Single-Pass Grad-CAM XAI</span>
        <span class="hero-pill">Interactive Plotly Diagrams</span>
      </div>
    </div>
    """),
    unsafe_allow_html=True,
)

# Sidebar controls
with st.sidebar:
    st.markdown("### 🎛️ Control Panel")
    conf_threshold = st.slider("Low-Confidence Warning (%)", 30, 90, 60)
    st.markdown("---")
    st.markdown("### 🔥 Grad-CAM Styling")
    colormap_name = st.selectbox("Heatmap Colormap", ["TURBO", "JET", "INFERNO", "VIRIDIS"], index=0)
    blend_alpha = st.slider("Overlay Opacity", 0.0, 1.0, 0.45, 0.05)
    hotspot_thresh = st.slider("Lesion Contour Threshold", 0.25, 0.85, 0.50, 0.05)

    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)
        st.markdown("---")
        st.markdown("### 📈 Model Metrics")
        st.metric("Validation Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        st.metric("Weighted F1-Score", f"{metrics['weighted_f1_score'] * 100:.2f}%")

    if os.path.exists(BENCH_PATH):
        with open(BENCH_PATH, "r") as f:
            bench = json.load(f)
        st.markdown("---")
        st.markdown("### ⚡ Model Size")
        st.caption(f"Keras: **{bench['keras_size_mb']} MB** ({bench['keras_latency_ms']} ms)")
        if bench.get("tflite_available"):
            st.caption(f"TFLite: **{bench['tflite_size_mb']} MB** ({bench['tflite_latency_ms']} ms)")

    if st.session_state["scan_history"]:
        st.markdown("---")
        st.caption(f"Saved scans this session: **{len(st.session_state['scan_history'])}**")

if model is None:
    st.warning(
        "Trained model not found in `models/`. Run `python train.py` first "
        "(or place `plant_disease_mobilenetv2.keras` and `class_names.json` inside `models/`)."
    )

# Main Navigation Tabs
tab_diag, tab_arch, tab_hist, tab_perf = st.tabs([
    "🔬 Diagnose Leaf",
    "🧠 Architecture & Coverage",
    "🕒 Scan History",
    "⚡ Efficiency & Metrics",
])

# ------------------------------------------------------------------
# TAB 1: DIAGNOSE LEAF
# ------------------------------------------------------------------
with tab_diag:
    in_upload, in_cam, in_sample = st.tabs(["📁 Upload Leaf Photo", "📸 Live Camera", "🎲 Quick Sample Leaf"])
    active_bytes = None
    active_label = None

    with in_upload:
        up = st.file_uploader("Upload a clear leaf photo (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
        if up is not None:
            active_bytes = up.getvalue()
            active_label = up.name

    with in_cam:
        cam = st.camera_input("Capture a close-up of a single leaf")
        if cam is not None:
            active_bytes = cam.getvalue()
            active_label = f"camera_{datetime.now().strftime('%H%M%S')}.jpg"

    with in_sample:
        if os.path.isdir(DATASET_DIR):
            folders = [d for d in sorted(os.listdir(DATASET_DIR)) if os.path.isdir(os.path.join(DATASET_DIR, d))]
            if folders:
                c_pick, c_btn = st.columns([3, 1])
                chosen_cls = c_pick.selectbox("Pick a class (or Random)", ["Random"] + folders)
                if c_btn.button("Load Sample", use_container_width=True):
                    lbl, raw = find_local_sample(None if chosen_cls == "Random" else chosen_cls)
                    st.session_state["sample_label"] = lbl
                    st.session_state["sample_bytes"] = raw
                if st.session_state["sample_bytes"] and active_bytes is None:
                    active_bytes = st.session_state["sample_bytes"]
                    active_label = st.session_state["sample_label"]
            else:
                st.info("No class folders found inside `dataset/`.")
        else:
            st.info("Place PlantVillage class folders in `dataset/` to enable instant random sample testing.")

    if active_bytes is None:
        st.markdown(
            clean_html("""
            <div class="info-card" style="text-align:center; padding:2.2rem;">
              <div style="font-size:2.6rem;">🍃</div>
              <div class="card-val" style="margin-top:0.3rem;">Upload or Capture a Leaf to Start</div>
              <div class="card-sub" style="font-style:normal; margin-top:0.4rem;">
                Supports Tomato, Potato, and Bell Pepper leaves &bull; Returns Disease Name, Confidence Gauge, Grad-CAM Lesion Focus, and Actionable Remedies.
              </div>
            </div>
            """),
            unsafe_allow_html=True,
        )
    else:
        img_hash = hashlib.md5(active_bytes).hexdigest()
        pil_img = Image.open(io.BytesIO(active_bytes))

        # Run preprocess + single-pass CNN + Grad-CAM ONLY ONCE per unique image (cached!)
        if model is not None and img_hash not in st.session_state["analysis_cache"]:
            t_start = time.perf_counter()
            batch_tensor, stages = preprocess_with_stages(pil_img)
            prep_ms = (time.perf_counter() - t_start) * 1000.0
            quality = assess_image_quality(pil_img)

            t_inf = time.perf_counter()
            if grad_model is not None:
                preds, heatmap, best_idx = predict_and_gradcam(batch_tensor, grad_model)
            else:
                preds = model(tf.cast(batch_tensor, tf.float32), training=False)[0].numpy()
                heatmap = np.zeros((7, 7), dtype=np.float32)
                best_idx = int(np.argmax(preds))
            infer_ms = (time.perf_counter() - t_inf) * 1000.0

            timings = {
                "prep_ms": prep_ms,
                "infer_ms": infer_ms,
                "total_ms": prep_ms + infer_ms,
            }
            st.session_state["analysis_cache"][img_hash] = {
                "stages": stages,
                "quality": quality,
                "preds": preds,
                "heatmap": heatmap,
                "best_idx": best_idx,
                "timings": timings,
            }

            # Append once to session history
            best_cls = class_names[best_idx]
            rem_tmp = get_remedy(best_cls)
            st.session_state["scan_history"].insert(0, {
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Image": active_label,
                "Crop": rem_tmp["crop"],
                "Condition": rem_tmp["disease"],
                "Pathogen": rem_tmp["pathogen"],
                "Confidence (%)": round(float(preds[best_idx]) * 100, 2),
                "Severity": rem_tmp["severity"],
                "Latency (ms)": round(timings["total_ms"], 1),
            })

        if model is not None:
            res = st.session_state["analysis_cache"][img_hash]
            stages = res["stages"]
            quality = res["quality"]
            preds = res["preds"]
            heatmap = res["heatmap"]
            best_idx = res["best_idx"]
            timings = res["timings"]

            best_class = class_names[best_idx]
            best_conf = float(preds[best_idx]) * 100.0
            remedy = get_remedy(best_class)

            # Live Timing Pipeline Diagram
            render_pipeline_ribbon(timings, conv_name)

            # Image Quality Banner
            if quality["issues"]:
                st.info(
                    f"📷 **Photo Quality: {quality['status']}** (Brightness: {quality['brightness']}, Sharpness: {quality['sharpness']}) — "
                    + " ".join(quality["issues"])
                )

            if best_conf < conf_threshold:
                st.warning(
                    f"⚠️ **Low Confidence ({best_conf:.2f}%)**: This image may be outside the 15 trained PlantVillage classes (Tomato, Potato, Bell Pepper) or taken with a busy background."
                )

            # Re-blend instantly using cached heatmap (zero CNN rerun!)
            overlay_rgb = overlay_gradcam(stages["denoised"], heatmap, alpha=blend_alpha, colormap_name=colormap_name)
            heatmap_only_rgb = make_heatmap_rgb(stages["denoised"], heatmap, colormap_name=colormap_name)
            contour_rgb, focus_pct = create_hotspot_view(stages["denoised"], heatmap, threshold=hotspot_thresh)

            # 4-Stage Visual Processing Strip
            st.markdown("#### Visual Diagnosis Pipeline")
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                st.image(stages["original"], caption="1. Original (224x224)", use_container_width=True)
            with p2:
                st.image(stages["contrast"], caption="2. Contrast Enhanced (CLAHE)", use_container_width=True)
            with p3:
                st.image(overlay_rgb, caption=f"3. Grad-CAM Blend ({int(blend_alpha*100)}%)", use_container_width=True)
            with p4:
                st.image(contour_rgb, caption=f"4. Focus Contours ({focus_pct:.1f}% area)", use_container_width=True)

            st.markdown("---")

            # Diagnosis Summary Cards
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(clean_html(f"""
                <div class="info-card">
                  <div class="card-label">Detected Crop</div>
                  <div class="card-val">{remedy['crop']}</div>
                  <div class="card-sub">Source: {active_label[:24]}</div>
                </div>
                """), unsafe_allow_html=True)
            with c2:
                st.markdown(clean_html(f"""
                <div class="info-card">
                  <div class="card-label">Condition</div>
                  <div class="card-val">{remedy['disease']}</div>
                  <div class="card-sub">{remedy['scientific']}</div>
                </div>
                """), unsafe_allow_html=True)
            with c3:
                sev_cls = sev_badge_class(remedy["severity"])
                st.markdown(clean_html(f"""
                <div class="info-card">
                  <div class="card-label">Pathogen &amp; Severity</div>
                  <div class="card-val">{remedy['pathogen']}</div>
                  <span class="status-pill {sev_cls}">Severity: {remedy['severity']}</span>
                </div>
                """), unsafe_allow_html=True)
            with c4:
                st.markdown(clean_html(f"""
                <div class="info-card">
                  <div class="card-label">Inference Speed</div>
                  <div class="card-val">{timings['total_ms']:.0f} ms</div>
                  <div class="card-sub">Single-pass MobileNetV2 + XAI</div>
                </div>
                """), unsafe_allow_html=True)

            # Interactive Plotly Charts Row
            ch1, ch2, ch3 = st.columns([1.05, 1.55, 1.0])

            with ch1:
                bar_color = "#16a34a" if best_conf >= 80 else ("#d97706" if best_conf >= conf_threshold else "#dc2626")
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=round(best_conf, 2),
                        title={"text": "Confidence Score", "font": {"size": 15, "color": "#0f172a"}},
                        number={"suffix": "%", "font": {"size": 32, "color": "#0f172a"}},
                        gauge={
                            "axis": {"range": [0, 100], "tickcolor": "#475569"},
                            "bar": {"color": bar_color},
                            "steps": [
                                {"range": [0, conf_threshold], "color": "#fee2e2"},
                                {"range": [conf_threshold, 80], "color": "#fef3c7"},
                                {"range": [80, 100], "color": "#dcfce7"},
                            ],
                            "threshold": {"line": {"color": "#0f172a", "width": 3}, "thickness": 0.8, "value": conf_threshold},
                        },
                    )
                )
                fig_gauge.update_layout(
                    height=265, margin=dict(l=18, r=18, t=42, b=10),
                    paper_bgcolor="rgba(255,255,255,0.95)", font={"color": "#0f172a"},
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

            with ch2:
                top_idx = np.argsort(preds)[::-1][:5][::-1]
                bar_labels = [f"{get_remedy(class_names[i])['crop']} — {get_remedy(class_names[i])['disease']}" for i in top_idx]
                bar_vals = [round(float(preds[i]) * 100, 2) for i in top_idx]
                bar_colors = ["#059669" if i == best_idx else "#94a3b8" for i in top_idx]

                fig_bar = go.Figure(
                    go.Bar(
                        x=bar_vals, y=bar_labels, orientation="h",
                        marker_color=bar_colors,
                        text=[f"{v:.1f}%" for v in bar_vals],
                        textposition="outside",
                    )
                )
                fig_bar.update_layout(
                    title={"text": "Top-5 Class Probabilities", "font": {"size": 15, "color": "#0f172a"}},
                    xaxis={"range": [0, min(115, max(bar_vals) + 18)], "title": "Probability (%)"},
                    height=265, margin=dict(l=10, r=18, t=42, b=28),
                    paper_bgcolor="rgba(255,255,255,0.95)",
                    plot_bgcolor="rgba(255,255,255,0.95)",
                    font={"color": "#0f172a"},
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with ch3:
                rest_pct = max(0.0, round(100.0 - focus_pct, 1))
                fig_donut = go.Figure(
                    go.Pie(
                        labels=["High-Attention Zone", "Background / Other"],
                        values=[focus_pct, rest_pct],
                        hole=0.62,
                        marker_colors=["#ea580c", "#d1fae5"],
                        textinfo="percent",
                    )
                )
                fig_donut.update_layout(
                    title={"text": "Grad-CAM Focus Share*", "font": {"size": 15, "color": "#0f172a"}},
                    height=265, margin=dict(l=10, r=10, t=42, b=16),
                    showlegend=True, legend={"orientation": "h", "y": -0.15},
                    paper_bgcolor="rgba(255,255,255,0.95)", font={"color": "#0f172a"},
                )
                st.plotly_chart(fig_donut, use_container_width=True)

            st.caption("*Focus Share represents the % of the image exceeding your Grad-CAM attention threshold (adjust in sidebar).")

            # Symptoms + Tabbed Remedies + Export
            st.markdown(clean_html(f"""
            <div class="rem-box">
              <b>Visual Symptoms to Confirm:</b> {remedy['symptoms']}
            </div>
            """), unsafe_allow_html=True)

            rt1, rt2, rt3 = st.tabs(["💊 Curative Actions", "🌿 Organic & Bio-Control", "🛡️ Preventive Care"])
            with rt1:
                for step in remedy["curative"]:
                    st.markdown(f"- {step}")
            with rt2:
                for step in remedy["organic"]:
                    st.markdown(f"- {step}")
            with rt3:
                for step in remedy["preventive"]:
                    st.markdown(f"- {step}")

            # Downloadable HTML Report
            report_html = build_html_report(
                remedy, best_conf, focus_pct,
                np_to_b64(stages["denoised"]), np_to_b64(overlay_rgb),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )
            st.download_button(
                "📄 Download Printable Diagnostic Report (HTML)",
                data=report_html,
                file_name=f"leaf_report_{remedy['crop'].lower().replace(' ', '_')}.html",
                mime="text/html",
            )


# ------------------------------------------------------------------
# TAB 2: INTERACTIVE ARCHITECTURE & DATASET COVERAGE
# ------------------------------------------------------------------
with tab_arch:
    st.markdown("### Interactive Model & System Architecture")
    render_interactive_architecture_widget(num_classes, conv_name)

    st.markdown("### 15-Class Crop & Pathogen Coverage Map")
    cov_df = get_all_classes_df(class_names)
    fig_sun = px.sunburst(
        cov_df,
        path=["Crop", "Pathogen", "Condition"],
        values="Count",
        color="Crop",
        color_discrete_sequence=["#059669", "#d97706", "#0284c7"],
        title="Click any slice to drill down: Crop → Pathogen → Disease Class",
    )
    fig_sun.update_layout(
        height=440, margin=dict(l=10, r=10, t=45, b=10),
        paper_bgcolor="rgba(255,255,255,0.95)", font={"color": "#0f172a"},
    )
    st.plotly_chart(fig_sun, use_container_width=True)

    st.dataframe(cov_df[["Crop", "Pathogen", "Condition", "Severity", "Class"]], use_container_width=True, hide_index=True)


# ------------------------------------------------------------------
# TAB 3: SCAN HISTORY
# ------------------------------------------------------------------
with tab_hist:
    st.markdown("### Session Scan History")
    if not st.session_state["scan_history"]:
        st.info("No leaves diagnosed yet in this session. Head to **Diagnose Leaf** to run a scan.")
    else:
        hdf = pd.DataFrame(st.session_state["scan_history"])
        hc1, hc2, hc3 = st.columns(3)
        hc1.metric("Total Scans", len(hdf))
        hc2.metric("Avg Confidence", f"{hdf['Confidence (%)'].mean():.2f}%")
        hc3.metric("Avg Latency", f"{hdf['Latency (ms)'].mean():.1f} ms")

        ch_a, ch_b = st.columns(2)
        with ch_a:
            fig_c = px.pie(
                hdf, names="Crop", title="Scanned Crops",
                hole=0.5, color_discrete_sequence=px.colors.qualitative.Safe,
            )
            fig_c.update_layout(paper_bgcolor="rgba(255,255,255,0.95)", font={"color": "#0f172a"}, height=300)
            st.plotly_chart(fig_c, use_container_width=True)
        with ch_b:
            fig_p = px.bar(
                hdf["Pathogen"].value_counts().reset_index(),
                x="Pathogen", y="count", title="Detected Pathogen Types",
                color="Pathogen",
            )
            fig_p.update_layout(
                paper_bgcolor="rgba(255,255,255,0.95)", plot_bgcolor="rgba(255,255,255,0.95)",
                font={"color": "#0f172a"}, height=300, showlegend=False,
            )
            st.plotly_chart(fig_p, use_container_width=True)

        st.dataframe(hdf, use_container_width=True, hide_index=True)

        b1, b2 = st.columns([1, 4])
        b1.download_button(
            "⬇️ Export CSV",
            data=hdf.to_csv(index=False).encode("utf-8"),
            file_name="plant_disease_scan_history.csv",
            mime="text/csv",
        )
        if b2.button("🗑️ Clear History"):
            st.session_state["scan_history"] = []
            st.session_state["analysis_cache"] = {}
            st.rerun()


# ------------------------------------------------------------------
# TAB 4: EFFICIENCY & EVALUATION METRICS
# ------------------------------------------------------------------
with tab_perf:
    st.markdown("### Model Efficiency: Keras vs. Quantized TFLite")
    if os.path.exists(BENCH_PATH):
        with open(BENCH_PATH, "r") as f:
            bench = json.load(f)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Parameters", f"{bench.get('parameters', 0):,}")
        m2.metric("Keras Size", f"{bench['keras_size_mb']} MB")
        if bench.get("tflite_available"):
            m3.metric("TFLite Size (FP16)", f"{bench['tflite_size_mb']} MB", f"-{bench['size_reduction_pct']}%")
            m4.metric("TFLite CPU Latency", f"{bench['tflite_latency_ms']} ms")
            comp_df = pd.DataFrame([
                {"Format": "Keras (.keras)", "Size (MB)": bench["keras_size_mb"], "Latency (ms)": bench["keras_latency_ms"]},
                {"Format": "TFLite (FP16)", "Size (MB)": bench["tflite_size_mb"], "Latency (ms)": bench["tflite_latency_ms"]},
            ])
            bc1, bc2 = st.columns(2)
            with bc1:
                f_sz = px.bar(comp_df, x="Format", y="Size (MB)", color="Format", title="Model Footprint (MB)", text="Size (MB)")
                f_sz.update_layout(paper_bgcolor="rgba(255,255,255,0.95)", plot_bgcolor="rgba(255,255,255,0.95)", font={"color": "#0f172a"}, showlegend=False, height=280)
                st.plotly_chart(f_sz, use_container_width=True)
            with bc2:
                f_lt = px.bar(comp_df, x="Format", y="Latency (ms)", color="Format", title="Average CPU Latency (ms)", text="Latency (ms)")
                f_lt.update_layout(paper_bgcolor="rgba(255,255,255,0.95)", plot_bgcolor="rgba(255,255,255,0.95)", font={"color": "#0f172a"}, showlegend=False, height=280)
                st.plotly_chart(f_lt, use_container_width=True)
        else:
            m3.metric("Keras CPU Latency", f"{bench['keras_latency_ms']} ms")
            m4.metric("TFLite", "Not exported")
    else:
        st.info("Run `python optimize_model.py` in your terminal to generate the quantized TFLite model and live efficiency benchmark.")

    st.markdown("---")
    st.markdown("### Training & Evaluation Artifacts")
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
        e2.metric("Precision", f"{metrics['weighted_precision']*100:.2f}%")
        e3.metric("Recall", f"{metrics['weighted_recall']*100:.2f}%")
        e4.metric("F1-Score", f"{metrics['weighted_f1_score']*100:.2f}%")
    else:
        st.info("Evaluation JSON (`metrics_summary.json`) not generated yet (saved automatically at the end of a full `train.py` run).")

    g1, g2 = st.columns(2)
    if os.path.exists(CURVES_PATH):
        g1.image(CURVES_PATH, caption="Training vs Validation Curves", use_container_width=True)
    if os.path.exists(CM_PATH):
        g2.image(CM_PATH, caption="Confusion Matrix", use_container_width=True)
