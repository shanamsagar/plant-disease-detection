"""Grad-CAM heatmaps showing which leaf regions drove the prediction.

Library use (the Streamlit app does this):
    cam, class_idx, probs = make_gradcam_heatmap(model, img)   # img: (H, W, 3), 0-255
    overlay, cam_full = overlay_heatmap(img, cam)

CLI:
    python src/gradcam.py --model models/efficientnetb0.keras --n 8
    python src/gradcam.py --model models/efficientnetb0.keras --image leaf.jpg
"""
import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

import preprocess as pp


def _last_4d_layer(model):
    """Last layer that outputs a feature map (batch, h, w, channels)."""
    for layer in reversed(model.layers):
        try:
            if len(layer.output.shape) == 4:
                return layer
        except (AttributeError, RuntimeError):
            continue
    raise ValueError("No convolutional feature map found in model")


def _find_base(model):
    """Transfer-learning models nest the backbone as a single sub-model."""
    return next((l for l in model.layers if isinstance(l, keras.Model)), None)


def make_gradcam_heatmap(model, img, class_index=None):
    """Return (cam in [0,1] at feature-map resolution, class index, class probabilities)."""
    x = tf.convert_to_tensor(np.asarray(img, dtype="float32")[None, ...])
    base = _find_base(model)

    if base is not None:
        idx = model.layers.index(base)
        pre = [l for l in model.layers[:idx]
               if not isinstance(l, keras.layers.InputLayer) and l.name != "augmentation"]
        post = [l for l in model.layers[idx + 1:] if not isinstance(l, keras.layers.Dropout)]
        grad_base = keras.Model(base.inputs, [_last_4d_layer(base).output, base.output])

        def forward(inp):
            h = inp
            for layer in pre:
                h = layer(h)
            conv, h = grad_base(h, training=False)
            for layer in post:
                h = layer(h)
            return conv, h
    else:
        grad_model = keras.Model(model.inputs, [_last_4d_layer(model).output, model.output])

        def forward(inp):
            return grad_model(inp, training=False)

    with tf.GradientTape() as tape:
        conv, preds = forward(x)
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        score = preds[:, class_index]

    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))                      # (1, channels)
    cam = tf.reduce_sum(conv * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy(), class_index, preds[0].numpy()


def overlay_heatmap(img, cam, alpha=0.4):
    """Blend a jet-coloured heatmap over the image. Returns (overlay uint8, full-size cam)."""
    img = np.uint8(np.clip(img, 0, 255))
    cam_full = tf.image.resize(cam[..., None], img.shape[:2]).numpy()[..., 0]
    cam_full = np.clip(cam_full, 0, 1)
    colored = matplotlib.colormaps["jet"](cam_full)[..., :3]
    blended = (1 - alpha) * img / 255.0 + alpha * colored
    return np.uint8(255 * np.clip(blended, 0, 1)), cam_full


def load_image(path):
    raw = tf.io.decode_image(tf.io.read_file(str(path)), channels=3, expand_animations=False)
    return tf.image.resize(raw, pp.IMG_SIZE).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/efficientnetb0.keras")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--image", help="single image; otherwise random test images are used")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="outputs/gradcam_samples.png")
    args = ap.parse_args()

    model = keras.models.load_model(args.model)
    class_names = json.loads(Path(args.model_dir, "class_names.json").read_text())

    if args.image:
        items = [(args.image, None)]
    else:
        test = json.loads(Path(args.model_dir, "splits.json").read_text())["test"]
        pick = np.random.default_rng(pp.SEED).choice(len(test["paths"]),
                                                     size=min(args.n, len(test["paths"])),
                                                     replace=False)
        items = [(test["paths"][i], test["labels"][i]) for i in pick]

    fig, axes = plt.subplots(len(items), 2, figsize=(6, 3.2 * len(items)), squeeze=False)
    wrap = lambda s: "\n".join(textwrap.wrap(s, 34))
    for row, (path, label) in enumerate(items):
        img = load_image(path)
        cam, idx, probs = make_gradcam_heatmap(model, img)
        overlay, _ = overlay_heatmap(img, cam)
        true_txt = f"True: {class_names[label]}" if label is not None else "Input"
        axes[row, 0].imshow(img.astype("uint8"))
        axes[row, 0].set_title(wrap(true_txt), fontsize=7)
        axes[row, 1].imshow(overlay)
        axes[row, 1].set_title(wrap(f"Pred: {class_names[idx]} ({probs[idx]:.0%})"), fontsize=7)
        for ax in axes[row]:
            ax.axis("off")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
