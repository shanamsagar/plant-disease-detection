"""Data preparation: load images, stratified split, resize, augment, normalize.

Works with any folder layout where the class is the image's parent folder, e.g.
    data/PlantVillage/Tomato_Early_blight/img001.jpg
Point --data-dir at the folder that contains the class folders.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
EXTS = {".jpg", ".jpeg", ".png"}
MIN_IMAGES_PER_CLASS = 10   # fewer than this cannot be split 70/15/15 sensibly


# ---------------------------------------------------------------- file listing
def list_images(data_dir):
    """Return (paths, integer labels, sorted class names)."""
    paths, names = [], []
    for p in sorted(Path(data_dir).rglob("*")):
        if p.suffix.lower() in EXTS:
            paths.append(str(p))
            names.append(p.parent.name)
    if not paths:
        raise FileNotFoundError(f"No images found under {data_dir}")
    class_names = sorted(set(names))
    idx = {c: i for i, c in enumerate(class_names)}
    labels = np.array([idx[n] for n in names])
    return np.array(paths), labels, class_names


def split_data(paths, labels, seed=SEED):
    """Stratified 70/15/15 train/val/test split."""
    from sklearn.model_selection import train_test_split  # lazy: keeps the deployed app light
    p_tr, p_tmp, y_tr, y_tmp = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=seed)
    p_va, p_te, y_va, y_te = train_test_split(
        p_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    return (p_tr, y_tr), (p_va, y_va), (p_te, y_te)


# ------------------------------------------------------------------ tf.data
def _load(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img.set_shape([*IMG_SIZE, 3])
    return img, label  # pixels stay in 0-255; normalization happens inside the model


def make_dataset(paths, labels, training=False, batch_size=BATCH_SIZE):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


# --------------------------------------------------- augmentation (train only)
def build_augmentation():
    """Random rotation, flips, zoom and brightness. Keras disables these layers
    automatically at inference, so they are safe to keep inside the saved model."""
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.08),                       # about +/-29 degrees
        layers.RandomZoom(0.15),
        layers.RandomBrightness(0.2, value_range=(0, 255)),
    ], name="augmentation")


# ------------------------------------------- per-backbone input normalization
@keras.utils.register_keras_serializable(package="plant")
class ResNetPreprocess(layers.Layer):
    """ResNet50 ImageNet weights expect BGR + mean subtraction (0-255 input).
    Import this module before keras.models.load_model() so the layer is found."""

    def call(self, x):
        return tf.keras.applications.resnet50.preprocess_input(x)


def scale_01():
    """Plain 0-1 normalization, used by the baseline CNN."""
    return layers.Rescaling(1.0 / 255)


def scale_minus1_1():
    """MobileNetV2 expects inputs in [-1, 1]."""
    return layers.Rescaling(1.0 / 127.5, offset=-1)


def passthrough():
    """EfficientNet (Keras) has its own rescaling built in; feed raw 0-255."""
    return layers.Rescaling(1.0)


# ----------------------------------------------------------------- helpers
def list_presplit(data_dir):
    """If data_dir holds train/ val/ test/ folders (as written by clean_data.py) use them as is."""
    root = Path(data_dir)
    if not all((root / s).is_dir() for s in ("train", "val", "test")):
        return None
    class_names = sorted(d.name for d in (root / "train").iterdir() if d.is_dir())
    idx = {c: i for i, c in enumerate(class_names)}
    splits = {}
    for s in ("train", "val", "test"):
        paths, labels = [], []
        for d in sorted((root / s).iterdir()):
            if not d.is_dir():
                continue
            if d.name not in idx:
                raise ValueError(f"Class '{d.name}' in {s}/ does not exist in train/")
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in EXTS:
                    paths.append(str(f))
                    labels.append(idx[d.name])
        splits[s] = (np.array(paths), np.array(labels))
    return splits, class_names


def probable_duplicates(paths, labels):
    """Count files that look like copies (same class, file name and size), e.g. a nested
    PlantVillage/PlantVillage folder. Cheap check; clean_data.py does the thorough one."""
    seen = Counter((int(l), Path(p).name, Path(p).stat().st_size) for p, l in zip(paths, labels))
    return sum(n - 1 for n in seen.values() if n > 1)


def get_splits(data_dir):
    """Return ({'train','val','test': (paths, labels)}, class_names) for either layout."""
    pre = list_presplit(data_dir)
    if pre is not None:
        return pre
    paths, labels, class_names = list_images(data_dir)
    rare = [f"{class_names[i]} ({n})" for i, n in enumerate(np.bincount(labels, minlength=len(class_names)))
            if n < MIN_IMAGES_PER_CLASS]
    if rare:
        raise ValueError(f"These classes have fewer than {MIN_IMAGES_PER_CLASS} images, too few to split "
                         f"70/15/15: {', '.join(rare)}. Remove those folders, or run src/clean_data.py, "
                         "which drops them.")
    dups = probable_duplicates(paths, labels)
    if dups:
        print(f"WARNING: about {dups} files look like duplicates (same class, name and size), for example "
              "from a nested folder. Splitting raw data can put copies of one image in both train and test "
              "and inflate accuracy. Run src/clean_data.py first and train on its output.", flush=True)
    train, val, test = split_data(paths, labels)
    return {"train": train, "val": val, "test": test}, class_names


def build_datasets(data_dir, batch_size=BATCH_SIZE):
    splits, class_names = get_splits(data_dir)
    return {
        "train": make_dataset(*splits["train"], training=True, batch_size=batch_size),
        "val": make_dataset(*splits["val"], batch_size=batch_size),
        "test": make_dataset(*splits["test"], batch_size=batch_size),
        "class_names": class_names,
        "train_labels": splits["train"][1],
        "splits": splits,
    }


def save_splits(splits, class_names, out_dir):
    """Persist the split so evaluate.py tests on exactly the same images."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {k: {"paths": v[0].tolist(), "labels": v[1].tolist()}
               for k, v in splits.items()}
    (out / "splits.json").write_text(json.dumps(payload))
    (out / "class_names.json").write_text(json.dumps(class_names, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Inspect dataset and write the split.")
    ap.add_argument("--data-dir", required=True,
                    help="raw class folders, or the train/val/test folders from clean_data.py")
    ap.add_argument("--out-dir", default="models")
    args = ap.parse_args()

    presplit = list_presplit(args.data_dir) is not None
    splits, class_names = get_splits(args.data_dir)
    total = sum(len(v[0]) for v in splits.values())
    print(f"{total} images, {len(class_names)} classes "
          f"({'pre-split folders' if presplit else 'random stratified 70/15/15 split'})")
    counts = {s: np.bincount(v[1], minlength=len(class_names)) for s, v in splits.items()}
    print(f"  {'class':50s} train   val  test")
    for i, name in enumerate(class_names):
        print(f"  {name:50s} {counts['train'][i]:5d} {counts['val'][i]:5d} {counts['test'][i]:5d}")
    save_splits(splits, class_names, args.out_dir)
    print(f"Saved splits.json and class_names.json to {args.out_dir}/")
