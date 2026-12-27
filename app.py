import json
import os
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

from gradcam import make_gradcam_heatmap, overlay_gradcam
from preprocess import preprocess_pil_image
from remedies import get_remedy

MODEL_PATH = os.path.join("models", "plant_disease_mobilenetv2.keras")
CLASSES_PATH = os.path.join("models", "class_names.json")
METRICS_PATH = os.path.join("models", "metrics_summary.json")

st.set_page_config(
    page_title="AI-Based Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASSES_PATH):
        return None, None
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)
    return model, class_names


with st.sidebar:
    st.title("🌿 Plant Disease AI")
    st.markdown("**Architecture:** MobileNetV2 (Transfer Learning)")
    st.markdown("**Explainability:** Grad-CAM Heatmap")
    show_gradcam = st.checkbox("Show Grad-CAM Heatmap", value=True)
    confidence_threshold = st.slider("Low-Confidence Warning (%)", 30, 90, 60)

    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)
        st.divider()
        st.subheader("Model Evaluation")
        st.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        st.metric("F1-Score", f"{metrics['weighted_f1_score'] * 100:.2f}%")

st.title("AI-Based Plant Disease Detection")
st.caption("Upload a leaf photo to detect diseases, inspect Grad-CAM lesion highlights, and get treatment remedies.")

model, class_names = load_artifacts()
if model is None:
    st.warning(
        "Trained model not found in `models/`. Run `python train.py` first "
        "(or copy `plant_disease_mobilenetv2.keras` and `class_names.json` into `models/`)."
    )

tab_upload, tab_camera = st.tabs(["Upload Leaf Image", "Capture with Camera"])
uploaded_file = None

with tab_upload:
    uploaded_file = st.file_uploader(
        "Choose a clear leaf image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )

with tab_camera:
    cam_image = st.camera_input("Take a photo of the leaf")
    if cam_image is not None:
        uploaded_file = cam_image

if uploaded_file is not None:
    pil_img = Image.open(uploaded_file)
    batch_tensor, display_rgb = preprocess_pil_image(pil_img)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Preprocessed Leaf Image (224x224)")
        st.image(display_rgb, use_container_width=True)

    if model is not None:
        with st.spinner("Analyzing leaf with MobileNetV2..."):
            preds = model.predict(batch_tensor, verbose=0)[0]
            top_indices = np.argsort(preds)[::-1][:3]
            best_idx = int(top_indices[0])
            best_class = class_names[best_idx]
            best_conf = float(preds[best_idx]) * 100.0

        if show_gradcam:
            with col2:
                st.subheader("Grad-CAM Lesion Focus")
                try:
                    heatmap = make_gradcam_heatmap(batch_tensor, model, pred_index=best_idx)
                    cam_img = overlay_gradcam(display_rgb, heatmap)
                    st.image(cam_img, use_container_width=True)
                except Exception as e:
                    st.info(f"Grad-CAM unavailable for this model graph: {e}")

        st.divider()
        remedy = get_remedy(best_class)

        if best_conf < confidence_threshold:
            st.warning(
                f"Low confidence ({best_conf:.2f}%). Try uploading a clearer, well-lit close-up of a single leaf."
            )

        res_col1, res_col2, res_col3 = st.columns(3)
        res_col1.metric("Crop", remedy["crop"])
        res_col2.metric("Detected Condition", remedy["disease"])
        res_col3.metric("Confidence Score", f"{best_conf:.2f}%")

        st.subheader("Top-3 Class Probabilities")
        top_df = pd.DataFrame(
            {
                "Class": [class_names[i].replace("___", " - ").replace("_", " ") for i in top_indices],
                "Confidence (%)": [round(float(preds[i]) * 100, 2) for i in top_indices],
            }
        ).set_index("Class")
        st.bar_chart(top_df)

        rem_col1, rem_col2 = st.columns(2)
        with rem_col1:
            st.subheader("Preventive Measures")
            for item in remedy["preventive"]:
                st.markdown(f"- {item}")
        with rem_col2:
            st.subheader("Curative Remedies")
            for item in remedy["curative"]:
                st.markdown(f"- {item}")
