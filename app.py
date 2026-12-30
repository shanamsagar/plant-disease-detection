import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import urllib.request
from PIL import Image
import os
import json

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌱", layout="wide")

CLASSES = ["Apple_Scab", "Tomato_Late_Blight", "Corn_Common_Rust", "Healthy"]
REMEDIES = {
    "Apple Scab": "1. Remove/destroy fallen leaves.\n2. Apply preventative fungicides.",
    "Tomato Late Blight": "1. Destroy affected plants.\n2. Avoid overhead watering.",
    "Corn Common Rust": "1. Plant resistant hybrids.\n2. Apply fungicides.",
    "Healthy": "1. Maintain standard watering and crop monitoring."
}

def download_model_if_needed():
    model_path = "models/best.keras"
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

if uploaded_file is not None:
    image = Image.open(uploaded_file)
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
        st.info(f"**Suggested Remedies:**\n{REMEDIES.get(predicted_class, '')}")
else:
    st.info("Upload a leaf image to start diagnosis.")
