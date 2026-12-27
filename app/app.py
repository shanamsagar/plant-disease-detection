"""Plant disease detector: upload a leaf photo, get disease, confidence, heatmap and advice.

Run locally:  streamlit run app/app.py
Override the model file with the MODEL_PATH environment variable.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
import tensorflow as tf
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import preprocess as pp                                    # noqa: E402  (registers custom layer)
from gradcam import make_gradcam_heatmap, overlay_heatmap  # noqa: E402
from recommend import get_recommendation, load_db          # noqa: E402


def default_model_path():
    """MODEL_PATH env var, else models/best.keras (written by deploy/build_space.py),
    else models/efficientnetb0.keras, else the first .keras file in models/."""
    if os.environ.get("MODEL_PATH"):
        return Path(os.environ["MODEL_PATH"])
    models = ROOT / "models"
    for name in ("best.keras", "efficientnetb0.keras"):
        if (models / name).exists():
            return models / name
    found = sorted(models.glob("*.keras"))
    return found[0] if found else models / "best.keras"


@st.cache_resource(show_spinner="Downloading model...")
def download_model(model_url):
    """Download a release asset once and cache it in the system temp directory."""
    digest = hashlib.sha256(model_url.encode("utf-8")).hexdigest()[:16]
    model_path = Path(tempfile.gettempdir()) / f"plant-disease-{digest}.keras"
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    with tempfile.NamedTemporaryFile(
        dir=model_path.parent, prefix=f"{model_path.name}.", delete=False
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        with temporary_path.open("wb") as output:
            with urllib.request.urlopen(model_url, timeout=120) as response:
                shutil.copyfileobj(response, output)
        if temporary_path.stat().st_size == 0:
            raise ValueError("The downloaded model file is empty.")
        temporary_path.replace(model_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return model_path


MODEL_PATH = default_model_path()
CLASS_NAMES_PATH = MODEL_PATH.parent / "class_names.json"
LOW_CONFIDENCE = 0.60

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿", layout="centered")

try:
    MODEL_URL = st.secrets.get("MODEL_URL")
except StreamlitSecretNotFoundError:
    MODEL_URL = None

if not os.environ.get("MODEL_PATH") and MODEL_URL is not None:
    parsed_model_url = urlparse(MODEL_URL) if isinstance(MODEL_URL, str) else None
    if parsed_model_url is None or parsed_model_url.scheme != "https" or not parsed_model_url.netloc:
        st.error("MODEL_URL must be an HTTPS URL.")
        st.stop()
    try:
        MODEL_PATH = download_model(MODEL_URL)
        CLASS_NAMES_PATH = ROOT / "models" / "class_names.json"
    except (OSError, ValueError, urllib.error.URLError) as error:
        st.error(f"Could not download the model from MODEL_URL: {error}")
        st.stop()


@st.cache_resource(show_spinner="Loading model...")
def load_assets():
    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = json.loads(CLASS_NAMES_PATH.read_text())
    db = load_db(Path(__file__).parent / "recommendations.json")
    model(np.zeros((1, *pp.IMG_SIZE, 3), dtype="float32"), training=False)  # warm-up
    return model, class_names, db


def show_image(img, caption):
    """Works on both new (width="stretch") and older Streamlit versions."""
    try:
        st.image(img, caption=caption, width="stretch")
    except TypeError:
        st.image(img, caption=caption, use_container_width=True)


def pretty(name):
    return name.replace("___", " - ").replace("__", " - ").replace("_", " ").strip()


if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
    st.error(f"Model files not found. Expected {MODEL_PATH} and {CLASS_NAMES_PATH}. "
             "Train a model first (see README) or set the MODEL_PATH environment variable.")
    st.stop()

try:
    model, class_names, db = load_assets()
except Exception as e:  # noqa: BLE001 - show a readable message instead of a traceback
    st.error(f"Could not load the model ({type(e).__name__}: {str(e)[:300]}). This server runs "
             f"TensorFlow {tf.__version__}; train and deploy with a matching TensorFlow/Keras version.")
    st.stop()

st.title("🌿 Plant Disease Detector")
st.caption("Upload a clear photo of a single leaf to check for common crop diseases.")

with st.sidebar:
    st.header("Settings")
    show_cam = st.checkbox("Show Grad-CAM heatmap", value=True,
                           help="Highlights the leaf regions the model focused on.")
    st.header("Tips for a good photo")
    st.markdown("- One leaf, filling most of the frame\n- Good daylight, no harsh shadows\n"
                "- Plain background if possible\n- Keep the leaf in focus")
    st.caption(f"{len(class_names)} classes supported")

uploaded = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
with st.expander("Or take a photo with your camera"):
    camera = st.camera_input("Take a photo of a leaf")
file = uploaded or camera

if file is None:
    st.info("Upload a leaf image to get started.")
    st.stop()

try:
    # exif_transpose: phone photos are often stored rotated and flagged with an EXIF orientation
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
except Exception:  # noqa: BLE001
    st.error("Could not read that file as an image. Please upload a JPG or PNG photo.")
    st.stop()
arr = tf.image.resize(np.asarray(image), pp.IMG_SIZE).numpy().astype("float32")

t0 = time.perf_counter()
probs = model(arr[None, ...], training=False).numpy()[0]
latency_ms = (time.perf_counter() - t0) * 1000

top = probs.argsort()[::-1][:3]
best = int(top[0])
confidence = float(probs[best])
rec = get_recommendation(class_names[best], db)

col1, col2 = st.columns(2)
with col1:
    show_image(image, "Your image")
if show_cam:
    with col2:
        with st.spinner("Computing heatmap..."):
            cam, _, _ = make_gradcam_heatmap(model, arr, best)
            overlay, _ = overlay_heatmap(arr, cam)
        show_image(overlay, "Model attention (Grad-CAM)")

st.subheader(f"{rec['crop']}: {rec['name']}")
st.metric("Confidence", f"{confidence:.1%}")

if confidence < LOW_CONFIDENCE:
    st.warning("The model is not confident about this image. Try a closer, well-lit photo of one "
               "leaf on a plain background, and treat this result with caution.")

severity = rec.get("severity", "moderate")
box = {"none": st.success, "moderate": st.warning, "high": st.error}.get(severity, st.warning)
box(rec["description"])

if rec["actions"]:
    st.markdown("**Suggested actions**")
    for action in rec["actions"]:
        st.markdown(f"- {action}")
if rec.get("prevention"):
    with st.expander("Prevention tips"):
        for tip in rec["prevention"]:
            st.markdown(f"- {tip}")

st.markdown("**Other possibilities**")
for i in top:
    st.progress(float(probs[i]), text=f"{pretty(class_names[int(i)])}: {probs[i]:.1%}")

st.caption(f"Prediction time: {latency_ms:.0f} ms on this server")
st.caption(db["disclaimer"])
