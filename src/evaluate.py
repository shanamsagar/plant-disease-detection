"""Evaluate a saved model on the held-out test split.

    python src/evaluate.py --model models/efficientnetb0.keras

Writes to outputs/: <name>_metrics.json, <name>_classification_report.csv/.txt,
<name>_confusion_matrix.png/.csv, <name>_top_confusions.csv
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from tensorflow import keras

import preprocess as pp  # also registers the ResNet50 preprocessing layer


def measure_latency(model, image_path, runs=50):
    """Single-image inference time in ms (includes a warm-up)."""
    img, _ = pp._load(image_path, 0)
    x = img.numpy()[None, ...]
    for _ in range(5):
        model(x, training=False)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x, training=False).numpy()
        times.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": float(np.mean(times)), "p95_ms": float(np.percentile(times, 95))}


def plot_confusion(cm, class_names, path):
    n = len(class_names)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * n), max(7, 0.45 * n)))
    sns.heatmap(cm_norm, ax=ax, cmap="Blues", vmin=0, vmax=1,
                xticklabels=class_names, yticklabels=class_names,
                annot=n <= 20, fmt=".2f", cbar_kws={"label": "fraction of true class"})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalized confusion matrix (test set)")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_confusions(cm, class_names, k=10):
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = [(int(off[i, j]), class_names[i], class_names[j])
             for i, j in zip(*np.nonzero(off))]
    pairs.sort(reverse=True)
    return pd.DataFrame(pairs[:k], columns=["count", "true_class", "predicted_as"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/efficientnetb0.keras")
    ap.add_argument("--splits", default="models/splits.json")
    ap.add_argument("--class-names", default="models/class_names.json")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--latency-runs", type=int, default=50)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    stem = Path(args.model).stem

    model = keras.models.load_model(args.model)
    class_names = json.loads(Path(args.class_names).read_text())
    test = json.loads(Path(args.splits).read_text())["test"]
    paths, y_true = np.array(test["paths"]), np.array(test["labels"])

    probs = model.predict(pp.make_dataset(paths, y_true), verbose=1)
    y_pred = probs.argmax(axis=1)
    labels = list(range(len(class_names)))

    acc = accuracy_score(y_true, y_pred)
    p_m, r_m, f_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)

    report_txt = classification_report(y_true, y_pred, labels=labels,
                                       target_names=class_names, digits=4, zero_division=0)
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                   output_dict=True, zero_division=0)
    (out / f"{stem}_classification_report.txt").write_text(report_txt)
    pd.DataFrame(report).T.to_csv(out / f"{stem}_classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        out / f"{stem}_confusion_matrix.csv")
    plot_confusion(cm, class_names, out / f"{stem}_confusion_matrix.png")
    conf = top_confusions(cm, class_names)
    conf.to_csv(out / f"{stem}_top_confusions.csv", index=False)

    latency = measure_latency(model, paths[0], args.latency_runs)
    metrics = {
        "model": args.model,
        "test_images": int(len(y_true)),
        "accuracy": float(acc),
        "macro": {"precision": float(p_m), "recall": float(r_m), "f1": float(f_m)},
        "weighted": {"precision": float(p_w), "recall": float(r_w), "f1": float(f_w)},
        "latency": latency,
        "model_size_mb": round(Path(args.model).stat().st_size / 1e6, 1),
        "parameters": int(model.count_params()),
    }
    (out / f"{stem}_metrics.json").write_text(json.dumps(metrics, indent=2))

    print(report_txt)
    print("Most confused class pairs:\n", conf.to_string(index=False))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
