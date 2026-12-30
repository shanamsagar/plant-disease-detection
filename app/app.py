import json
import os
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import h5py
import keras
from keras import layers
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

CLASSES = ["Apple Scab", "Corn Common Rust", "Tomato Late Blight", "Healthy"]
RECOMMENDATIONS = {
    "Apple Scab": "1. Remove and destroy fallen leaves. 2. Prune canopy for airflow. 3. Apply labeled protectant sprays early.",
    "Corn Common Rust": "1. Use resistant hybrids. 2. Scout early whorls. 3. Apply foliar fungicide only if thresholds are exceeded.",
    "Tomato Late Blight": "1. Cull infected leaves immediately. 2. Avoid overhead irrigation. 3. Treat before prolonged wet weather.",
    "Healthy": "1. Keep balanced watering and nutrition. 2. Inspect foliage weekly for early lesions.",
}

st.set_page_config(page_title="LeafGuard Dashboard", page_icon="🌿", layout="wide")


def get_secret_or_env(key: str) -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, "").strip()


def build_flat_model() -> keras.Model:
    base = keras.applications.MobileNetV2(
        include_top=False,
        weights=None,
        input_shape=(224, 224, 3),
    )
    x = layers.GlobalAveragePooling2D(name="global_average_pooling2d")(base.output)
    x = layers.Dropout(0.2, name="dropout")(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax", name="dense")(x)
    return keras.Model(base.input, outputs, name="leafguard_flat")


def download_model(url: str, token: str, dest: Path) -> None:
    part = dest.with_suffix(".part")
    headers = {"User-Agent": "LeafGuard-Streamlit", "Accept": "application/octet-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if not part.exists() or part.stat().st_size < 1024 * 100:
            raise RuntimeError("Downloaded model file is missing or unexpectedly small.")
        part.replace(dest)
    except urllib.error.HTTPError as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Model download failed (HTTP {exc.code}) from {url}") from exc
    except Exception:
        part.unlink(missing_ok=True)
        raise


def model_tag(url: str) -> str:
    parts = url.rstrip("/").split("/")
    for i, part in enumerate(parts):
        if part == "download" and i + 1 < len(parts):
            tag = parts[i + 1]
            if tag:
                return "".join(c if c.isalnum() or c in ".-_ " else "_" for c in tag)
    tag = get_secret_or_env("MODEL_TAG")
    if tag:
        return "".join(c if c.isalnum() or c in ".-_ " else "_" for c in tag)
    import hashlib
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]


@st.cache_resource(show_spinner="Loading LeafGuard MobileNetV2 model...")
def load_weights_model() -> tuple[keras.Model, str]:
    url = get_secret_or_env("MODEL_URL")
    token = get_secret_or_env("GITHUB_TOKEN")
    root = Path(__file__).resolve().parent.parent
    local_candidates = [
        root / "models" / "leafguard.keras",
        Path("/tmp/leafguard.keras"),
    ]

    model_path = next(
        (p for p in local_candidates if p.exists() and p.stat().st_size > 1024),
        None,
    )
    if model_path is None and url:
        target = Path(f"/tmp/leafguard-{model_tag(url)}.keras")
        if not target.exists() or target.stat().st_size < 1024:
            download_model(url, token, target)
        model_path = target

    if model_path is None:
        model = build_flat_model()
        return model, "untrained (no MODEL_URL or local leafguard.keras)"

    try:
        model = keras.saving.load_model(str(model_path), compile=False)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load LeafGuard model '{model_path.name}': {exc}"
        ) from exc

    if model.output_shape[-1] != len(CLASSES):
        raise RuntimeError(
            f"Loaded model has {model.output_shape[-1]} outputs; "
            f"expected {len(CLASSES)}."
        )
    return model, f"loaded ({model_path.name})"


def find_last_conv_layer(model: keras.Model):
    for submodel in model.layers:
        if isinstance(submodel, keras.Model):
            for candidate in reversed(submodel.layers):
                if candidate.name == "out_relu":
                    return submodel, candidate
            for candidate in reversed(submodel.layers):
                if isinstance(candidate, layers.Conv2D):
                    return submodel, candidate
    for layer in reversed(model.layers):
        if layer.name == "out_relu":
            return model, layer
    for layer in reversed(model.layers):
        if isinstance(layer, layers.Conv2D):
            return model, layer
    raise LookupError("No Conv2D or out_relu layer found for Grad-CAM.")


def prepare_image(model: keras.Model, rgb_img: np.ndarray) -> np.ndarray:
    """Use MobileNet preprocessing only for a MobileNet-backed model."""
    is_mobilenet = any(
        isinstance(layer, keras.Model) and "mobilenet" in layer.name.lower()
        for layer in model.layers
    )
    is_mobilenet = is_mobilenet or any(
        "mobilenet" in layer.name.lower()
        for layer in model.layers
        if hasattr(layer, "name")
    )
    if is_mobilenet:
        image = keras.applications.mobilenet_v2.preprocess_input(
            rgb_img.astype(np.float32)
        )
    else:
        image = rgb_img.astype(np.float32)
    return np.expand_dims(image, 0)


def make_gradcam_overlay(model: keras.Model, rgb_img: np.ndarray, class_idx: int, alpha: float) -> np.ndarray:
    container, target_layer = find_last_conv_layer(model)
    batch = prepare_image(model, rgb_img)

    if container is model:
        grad_model = keras.Model(model.inputs, [target_layer.output, model.output])
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(batch, training=False)
            loss = predictions[:, class_idx]
    else:
        feat_extractor = keras.Model(container.inputs, [target_layer.output, container.output])
        head_layers = [
            layer
            for layer in model.layers
            if layer.name not in ("input_image", "mobilenetv2_base")
        ]
        with tf.GradientTape() as tape:
            conv_outputs, base_out = feat_extractor(batch, training=False)
            tape.watch(conv_outputs)
            x = base_out
            for layer in head_layers:
                x = layer(x, training=False)
            loss = x[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        raise RuntimeError("Gradient tape returned None for target layer.")
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.maximum(tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1), 0.0)
    denom = tf.math.reduce_max(heatmap)
    heatmap = (heatmap / (denom + 1e-8)).numpy()

    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    heatmap_rgb = cv2.resize(heatmap_rgb, (rgb_img.shape[1], rgb_img.shape[0]))
    return np.clip((1.0 - alpha) * rgb_img + alpha * heatmap_rgb, 0, 255).astype(np.uint8)


with st.sidebar:
    st.title("🌿 LeafGuard")
    alpha = st.slider("Grad-CAM Overlay Opacity", 0.1, 0.9, 0.45, 0.05)
    uploaded = st.file_uploader("Upload Leaf Image", type=["jpg", "jpeg", "png"])

st.markdown("### Plant Disease Diagnostic Dashboard")
model, weights_status = load_weights_model()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Classes", str(len(CLASSES)))
k2.metric("Resolution", "224 × 224")
k3.metric("Backbone", "MobileNetV2")
k4.metric("Weights", weights_status)

if uploaded:
    pil_img = Image.open(uploaded).convert("RGB").resize((224, 224))
    rgb_img = np.asarray(pil_img, dtype=np.uint8)
    batch = prepare_image(model, rgb_img)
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
            data=json.dumps(
                {
                    "prediction": label,
                    "confidence": float(probs[top_idx]),
                    "weights": weights_status,
                },
                indent=2,
            ),
            file_name="diagnosis.json",
            mime="application/json",
        )
    with tab_meta:
        st.json({"weights_status": weights_status, "opacity": alpha, "classes": CLASSES})
else:
    st.info("Upload a leaf image in the sidebar to run classification, Grad-CAM, and care recommendations.")
