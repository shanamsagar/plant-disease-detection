"""Train and evaluate several models on the same split, then compare them.

    python src/compare_models.py --data-dir data/clean
    python src/compare_models.py --data-dir data/clean --models efficientnetb0 resnet50 --epochs 5

Each model is trained by src/train.py and evaluated by src/evaluate.py in its own process (so GPU
memory is freed between runs, and one failure, e.g. out-of-memory, does not stop the others).
Writes outputs/model_comparison.csv, outputs/model_comparison.md and outputs/model_comparison.png.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = Path("outputs")


def run(cmd):
    print("\n$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def collect(name):
    hist = json.loads((OUT / f"{name}_history.json").read_text())
    met = json.loads((OUT / f"{name}_metrics.json").read_text())
    return {
        "model": name,
        "accuracy": met["accuracy"],
        "macro_precision": met["macro"]["precision"],
        "macro_recall": met["macro"]["recall"],
        "macro_f1": met["macro"]["f1"],
        "params_millions": round(met["parameters"] / 1e6, 2),
        "size_mb": met["model_size_mb"],
        "latency_ms": round(met["latency"]["mean_ms"], 1),
        "train_minutes": round(hist["train_minutes"], 1),
    }


def write_outputs(rows):
    cols = list(rows[0])
    with open(OUT / "model_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    def fmt(k, v):
        return f"{v:.4f}" if k in ("accuracy", "macro_precision", "macro_recall", "macro_f1") else str(v)

    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(fmt(k, r[k]) for k in cols) + " |" for r in rows]
    (OUT / "model_comparison.md").write_text("\n".join(md) + "\n")

    names = [r["model"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = range(len(names))
    axes[0].bar([i - 0.2 for i in x], [r["accuracy"] for r in rows], 0.4, label="accuracy", color="#2f7d4f")
    axes[0].bar([i + 0.2 for i in x], [r["macro_f1"] for r in rows], 0.4, label="macro F1", color="#6aa9d8")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Test accuracy and macro F1")
    axes[0].legend()
    axes[1].bar(names, [r["size_mb"] for r in rows], color="#b0b7c3")
    axes[1].set_title("Model file size (MB)")
    axes[2].bar(names, [r["latency_ms"] for r in rows], color="#e0a458")
    axes[2].set_title("Inference latency (ms / image)")
    for ax in axes:
        ax.set_xticks(list(range(len(names))))
        ax.set_xticklabels(names, rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--models", nargs="+",
                    default=["baseline", "mobilenetv2", "efficientnetb0", "resnet50", "vgg16"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--finetune-epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--weights", default="imagenet", choices=["imagenet", "none"])
    ap.add_argument("--class-weights", action="store_true")
    ap.add_argument("--deploy-max-mb", type=float, default=30,
                    help="size limit used when suggesting a model for free-tier hosting")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    rows, failed = [], []
    for name in args.models:
        try:
            cmd = [sys.executable, HERE / "train.py", "--data-dir", args.data_dir, "--model", name,
                   "--epochs", args.epochs, "--finetune-epochs", args.finetune_epochs,
                   "--batch-size", args.batch_size, "--weights", args.weights]
            if args.class_weights:
                cmd.append("--class-weights")
            run(cmd)
            run([sys.executable, HERE / "evaluate.py", "--model", f"models/{name}.keras"])
            rows.append(collect(name))
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"!! {name} failed: {e}", flush=True)
            failed.append(name)

    if not rows:
        raise SystemExit("All models failed.")
    rows.sort(key=lambda r: (-r["macro_f1"], r["size_mb"]))
    write_outputs(rows)

    print("\n" + (OUT / "model_comparison.md").read_text())
    best = rows[0]
    print(f"Best macro F1: {best['model']} ({best['macro_f1']:.4f}, accuracy {best['accuracy']:.4f})")
    light = [r for r in rows if r["size_mb"] <= args.deploy_max_mb]
    if light:
        print(f"Best under {args.deploy_max_mb:.0f} MB (for free-tier hosting): "
              f"{light[0]['model']} ({light[0]['macro_f1']:.4f} F1, {light[0]['size_mb']} MB)")
    if failed:
        print("Failed:", ", ".join(failed))


if __name__ == "__main__":
    main()
