import json
import os
import urllib.request
import urllib.error
from pathlib import Path

import cv2
import keras
from keras import layers
import numpy as np
from PIL import Image
import streamlit as st

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

CLASSES = ["Apple Scab", "Corn Common Rust", "Tomato Late Blight", "Healthy"]
RECOMMENDATIONS = {
    "Apple Scab": "1. Remove and destroy fallen leaves. 2. Prune canopy for airflow. 3. Apply labeled protectant sprays early.",
    "Corn Common Rust": "1. Use resistant hybrids. 2. Scout early whorls. 3. Apply foliar fungicide only if thresholds are exceeded.",
    "Tomato Late Blight": "1. Cull infected leaves immediately. 2. Avoid overhead irrigation. 3. Treat before prolonged wet weather.",
    "Healthy": "1. Keep balanced watering and nutrition. 2. Inspect foliage weekly for early lesions.",
}

st.set_page_config(page_title="LeafGuard Dashboard", page_icon="🌿", layout="wide")


def get_model_url() -> str:
    if "MODEL_URL" in st.secrets:
        return str(st.secrets["MODEL_URL"]).strip()
    return os.getenv("MODEL_URL", "").strip()


OWNER, REPO = "shanamsagar", "plant-disease-detection"
TAG, ASSET_NAME = "v1.0.0", "best.weights.h5"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def download_private_asset(token: str, dest: Path, tmp: Path) -> None:
    api = f"https://api.github.com/repos/{OWNER}/{REPO}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "LeafGuard-Streamlit",
    }

    release_req = urllib.request.Request(
        f"{api}/releases/tags/{TAG}", headers=headers
    )
    with urllib.request.urlopen(release_req, timeout=60) as response:
        assets = json.load(response)["assets"]
    asset = next((item for item in assets if item["name"] == ASSET_NAME), None)
    if asset is None:
        raise RuntimeError(
            f"Asset {ASSET_NAME!r} not found in release {TAG}; "
            f"found: {[item['name'] for item in assets]}"
        )

    headers["Accept"] = "application/octet-stream"
    asset_req = urllib.request.Request(
        f"{api}/releases/assets/{asset['id']}", headers=headers
    )
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(asset_req, timeout=60) as response:
            data = response.read()
    except urllib.error.HTTPError as exc:
        if exc.code not in (301, 302, 303, 307, 308):
            raise
        location = exc.headers["Location"]
        with urllib.request.urlopen(location, timeout=120) as response:
            data = response.read()

    tmp.write_bytes(data)
    tmp.replace(dest)


@st.cache_resource(show_spinner="Loading MobileNetV2 weights...")
def load_weights_model() -> keras.Model:
    url = get_model_url()
    token = (
        st.secrets.get("GITHUB_TOKEN")
        if "GITHUB_TOKEN" in st.secrets
        else os.getenv("GITHUB_TOKEN", "")
    )
    token = str(token).strip()
    weights_path = Path("/tmp/best.weights.h5")
    tmp_path = Path("/tmp/best.weights.h5.part")

    if url and not weights_path.exists():
        try:
            if token:
                download_private_asset(token, weights_path, tmp_path)
            else:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "LeafGuard-Streamlit"}
                )
                with urllib.request.urlopen(req, timeout=60) as response:
                    tmp_path.write_bytes(response.read())
                tmp_path.replace(weights_path)
        except urllib.error.HTTPError as exc:
            tmp_path.unlink(missing_ok=True)
            st.error(
                f"Failed to download weights: HTTP {exc.code} from {exc.url}"
            )
            st.stop()
        except (urllib.error.URLError, TimeoutError, StopIteration, KeyError) as exc:
            tmp_path.unlink(missing_ok=True)
            st.error(f"Failed to download weights: {exc!r}")
            st.stop()
        except RuntimeError as exc:
            tmp_path.unlink(missing_ok=True)
            st.error(f"Failed to download weights: {exc}")
            st.stop()

    inputs = keras.Input(shape=(224, 224, 3))
    base = keras.applications.MobileNetV2(
        include_top=False, weights=None, input_tensor=inputs, name="mobilenetv2_base"
    )
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    if not weights_path.exists():
        st.error(
            "Model weights are missing; check the weights URL and GITHUB_TOKEN."
        )
        st.stop()
    model.load_weights(str(weights_path))
    return model


def make_gradcam_overlay(model: keras.Model, rgb_img: np.ndarray, class_idx: int, alpha: float) -> np.ndarray:
    last_conv = next(layer.name for layer in reversed(model.layers) if isinstance(layer, layers.Conv2D))
    grad_model = keras.Model(model.inputs, [model.get_layer(last_conv).output, model.output])
    batch = np.expand_dims(keras.applications.mobilenet_v2.preprocess_input(rgb_img.astype(np.float32)), 0)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(batch)
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.maximum(tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1), 0)
    denom = tf.math.reduce_max(heatmap)
    heatmap = (heatmap / (denom + 1e-8)).numpy()

    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    heatmap_rgb = cv2.resize(heatmap_rgb, (rgb_img.shape[1], rgb_img.shape[0]))
    return np.clip((1 - alpha) * rgb_img + alpha * heatmap_rgb, 0, 255).astype(np.uint8)


with st.sidebar:
    st.title("🌿 LeafGuard")
    token = (
        st.secrets.get("GITHUB_TOKEN")
        if "GITHUB_TOKEN" in st.secrets
        else os.getenv("GITHUB_TOKEN", "")
    )
    token = str(token).strip()
    st.sidebar.write("Token found:", bool(token), "length:", len(token))
    alpha = st.slider("Grad-CAM Overlay Opacity", 0.1, 0.9, 0.45, 0.05)
    uploaded = st.file_uploader("Upload Leaf Image", type=["jpg", "jpeg", "png"])

st.markdown("### Plant Disease Diagnostic Dashboard")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Classes", "4")
k2.metric("Resolution", "224 × 224")
k3.metric("Backbone", "MobileNetV2")
k4.metric("Explainability", "Grad-CAM")

model = load_weights_model()

if uploaded:
    pil_img = Image.open(uploaded).convert("RGB").resize((224, 224))
    rgb_img = np.asarray(pil_img, dtype=np.uint8)
    batch = np.expand_dims(keras.applications.mobilenet_v2.preprocess_input(rgb_img.astype(np.float32)), 0)
    probs = model.predict(batch, verbose=0)[0]
    top_idx = int(np.argmax(probs))
    label = CLASSES[top_idx]

    tab_diag, tab_care, tab_meta = st.tabs(["Diagnosis & Grad-CAM", "Care Protocol", "Model Card"])
    with tab_diag:
        c_left, c_mid, c_right = st.columns([1, 1, 1.2])
        c_left.image(rgb_img, caption="Original Leaf", use_container_width=True)
        try:
            overlay = make_gradcam_overlay(model, rgb_img, top_idx, alpha)
            c_mid.image(overlay, caption="Grad-CAM Overlay", use_container_width=True)
        except Exception as exc:
            c_mid.warning(f"Grad-CAM fallback: {exc}")
        c_right.metric("Prediction", label, f"{probs[top_idx]:.1%}")
        for idx in np.argsort(-probs):
            c_right.progress(float(probs[idx]), text=f"{CLASSES[idx]} — {probs[idx]:.1%}")
    with tab_care:
        st.info(RECOMMENDATIONS[label])
        st.download_button(
            "Download Diagnosis JSON",
            data=json.dumps({"prediction": label, "confidence": float(probs[top_idx])}, indent=2),
            file_name="diagnosis.json",
            mime="application/json",
        )
    with tab_meta:
        st.json({"weights_source": "GitHub Releases (best.weights.h5)", "opacity": alpha, "classes": CLASSES})
else:
    st.info("Upload a leaf image in the sidebar to run classification, Grad-CAM, and care recommendations.")
