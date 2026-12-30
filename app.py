import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import urllib.request
from PIL import Image
import os
import json

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌱", layout="wide")

MODEL_PATH = "models/best.keras"

CLASSES = ["Apple Scab", "Tomato Late Blight", "Corn Common Rust", "Healthy"]
RECOMMENDATIONS = {
    "Apple Scab": "1. Remove and destroy fallen leaves in autumn. 2. Prune for airflow. 3. Apply a labeled fungicide early in the season if needed.",
    "Corn Common Rust": "1. Favor resistant hybrids. 2. Scout early whorls. 3. Use targeted foliar fungicides only when threshold pressure warrants.",
    "Tomato Late Blight": "1. Remove infected foliage immediately. 2. Avoid overhead watering. 3. Apply protectant fungicides before wet periods.",
    "Healthy": "1. Maintain balanced watering and soil nutrition. 2. Keep monitoring leaves weekly for early lesions."
}

def download_model_if_needed():
    model_path = MODEL_PATH
    if not os.path.exists(model_path):
        os.makedirs("models", exist_ok=True)
        model_url = st.secrets.get("MODEL_URL")
        if model_url:
            try:
                with st.spinner("Downloading 4-class model..."):
                    urllib.request.urlretrieve(model_url, model_path)
                st.success("Model downloaded successfully!")
            except Exception as e:
                st.error(f"Failed to download model: {e}")
    return model_path

model_file_path = download_model_if_needed()

@st.cache_resource
def load_plant_model(path):
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        try:
            return tf.keras.models.load_model(path, compile=False)
        except Exception as e:
            st.error(f"Error loading model: {e}")
    return None

model = load_plant_model(model_file_path)
st.title("🌱 Plant Disease Diagnosis (4-Class Checkpoint)")
uploaded_file = st.file_uploader("Upload leaf image...", type=["jpg", "jpeg", "png"])

def make_grad_cam(model, image_batch, predicted_index):
    conv_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            conv_layer = layer
            break
    if conv_layer is None:
        return None

    grad_model = tf.keras.models.Model(
        model.inputs,
        [conv_layer.output, model.output],
    )
    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(image_batch, training=False)
        target = predictions[:, predicted_index]
    gradients = tape.gradient(target, conv_output)
    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_output[0] * pooled_gradients, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    heatmap = cv2.resize(heatmap.numpy(), (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    return cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=300)
    if model is not None:
        img_np = np.array(image)
        img_resized = cv2.resize(img_np, (224, 224)) / 255.0
        img_batch = np.expand_dims(img_resized, axis=0)
        preds = model.predict(img_batch)
        pred_idx = np.argmax(preds[0])
        predicted_class = CLASSES[pred_idx]
        confidence = preds[0][pred_idx]
        st.success(f"Prediction: **{predicted_class}** with {confidence*100:.2f}% confidence.")
        st.info(f"**Recommended Actions:**\n{RECOMMENDATIONS.get(predicted_class, '')}")

        grad_cam = make_grad_cam(model, img_batch, pred_idx)
        if grad_cam is not None:
            base_image = cv2.resize(img_np[:, :, :3], (224, 224))
            base_image = cv2.cvtColor(base_image, cv2.COLOR_RGB2BGR)
            overlay = cv2.addWeighted(base_image, 0.6, grad_cam[:, :, ::-1], 0.4, 0)
            overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
            st.subheader("Grad-CAM")
            st.image(overlay, caption=f"Regions influencing {predicted_class}", use_container_width=True)
else:
    st.info("Upload a leaf image to start diagnosis.")
