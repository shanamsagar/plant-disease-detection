"""Clean a raw PlantVillage-style dataset and write a model-ready, pre-split copy.

    python src/clean_data.py --data-dir data/PlantVillage --out-dir data/clean

What it does (in this order)
  1. Finds every image; the class is the parent folder name. Non-image files are skipped.
  2. Removes unreadable / truncated / corrupt files, images with a side under 64 px,
     and blank (near-uniform) images.
  3. Removes exact duplicates (same bytes). This also fixes datasets that were unzipped with a
     nested duplicate folder such as PlantVillage/PlantVillage. The same file under two
     different classes is a label conflict, so every copy of it is dropped.
  4. Removes near-duplicates inside a class (256-bit perceptual dHash, distance <= --near-dup-dist).
     Cross-class near-duplicates are only reported, not removed.
  5. Drops classes with fewer than --min-per-class images.
  6. Converts everything to RGB JPEG (max side 512 px) and writes a stratified 70/15/15 split to
     <out-dir>/{train,val,test}/<class>/. Duplicates are removed BEFORE splitting, so no image
     can appear in both train and test.
  7. Writes reports to --report-dir: cleaning_report.json, removed_files.csv,
     class_distribution.csv and class_distribution.png.

Then train with:  python src/train.py --data-dir data/clean --model efficientnetb0
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

EXTS = {".jpg", ".jpeg", ".png"}
MIN_SIDE = 64      # px; smaller images are dropped
MAX_SIDE = 512     # px; larger images are downscaled (never upscaled)
MIN_STD = 5.0      # pixel std-dev below this means a blank image


def inspect_image(path):
    """Worker: validate one image and compute its md5 and perceptual (dHash) fingerprint."""
    info = {"path": path, "ok": False, "reason": ""}
    try:
        info["md5"] = hashlib.md5(Path(path).read_bytes()).hexdigest()
        with Image.open(path) as im:
            im.verify()                       # catches many corrupt files
        with Image.open(path) as im:
            im.load()                         # catches truncated files
            w, h = im.size
            info.update(w=w, h=h, mode=im.mode)
            if min(w, h) < MIN_SIDE:
                info["reason"] = "too_small"
                return info
            rgb = im.convert("RGB")           # grayscale / palette / RGBA -> RGB
        if np.asarray(rgb.resize((64, 64)), dtype=np.float32).std() < MIN_STD:
            info["reason"] = "blank_image"
            return info
        gray = np.asarray(rgb.convert("L").resize((17, 16), Image.LANCZOS), dtype=np.int16)
        bits = (gray[:, 1:] > gray[:, :-1]).flatten()          # 256-bit difference hash
        info["dhash"] = int("".join("1" if b else "0" for b in bits), 2)
        info["ok"] = True
    except Exception as e:  # noqa: BLE001 - any failure means the file is unusable
        info["reason"] = f"unreadable ({type(e).__name__})"
    return info


def hamming(a, b):
    return bin(a ^ b).count("1")


def drop_near_duplicates(items, max_dist, removed):
    """Greedy near-duplicate removal within a class.

    The 256-bit hash is split into sixteen 16-bit bands. Two hashes within Hamming distance 15 must
    share at least one identical band (pigeonhole), so only same-band candidates are compared."""
    kept, cross = [], []
    buckets = defaultdict(list)
    for it in items:
        h = it["dhash"]
        keys = [(b, (h >> (16 * b)) & 0xFFFF) for b in range(16)]
        dup, seen = False, set()
        for k in keys:
            for j in buckets[k]:
                if j in seen:
                    continue
                seen.add(j)
                other = kept[j]
                if hamming(h, other["dhash"]) <= max_dist:
                    if other["cls"] == it["cls"]:
                        dup = True
                        break
                    cross.append((it["path"], it["cls"], other["path"], other["cls"]))
            if dup:
                break
        if dup:
            removed.append((it["path"], it["cls"], "near_duplicate"))
            continue
        kept.append(it)
        for k in keys:
            buckets[k].append(len(kept) - 1)
    return kept, cross


def save_clean(info, dest):
    """Write an RGB JPEG. Files that are already RGB JPEGs of sane size are copied untouched."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = info["path"]
    if (Path(src).suffix.lower() in {".jpg", ".jpeg"} and info["mode"] == "RGB"
            and max(info["w"], info["h"]) <= MAX_SIDE):
        shutil.copy2(src, dest)
        return False
    with Image.open(src) as im:
        im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        im.save(dest, "JPEG", quality=95)
    return True


def plot_distribution(rows, path):
    names = [r[0] for r in rows]
    raw = [r[1] for r in rows]
    clean = [r[2] for r in rows]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, max(4, 0.38 * len(names) + 1.5)))
    ax.barh(y - 0.2, raw, height=0.4, label="raw", color="#b0b7c3")
    ax.barh(y + 0.2, clean, height=0.4, label="after cleaning", color="#2f7d4f")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("images")
    ax.set_title("Images per class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="data/clean")
    ap.add_argument("--report-dir", default="outputs")
    ap.add_argument("--near-dup-dist", type=int, default=3,
                    help="max dHash Hamming distance (of 256 bits) treated as a duplicate; "
                         "0 turns near-duplicate removal off (0-15)")
    ap.add_argument("--min-per-class", type=int, default=10)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing --out-dir")
    args = ap.parse_args()
    if not 0 <= args.near_dup_dist <= 15:
        ap.error("--near-dup-dist must be between 0 and 15")

    root, out = Path(args.data_dir), Path(args.out_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"{out} is not empty. Use --overwrite to replace it.")
        shutil.rmtree(out)
    if out.resolve() == root.resolve() or root.resolve() in out.resolve().parents:
        raise SystemExit("--out-dir must be outside --data-dir")

    # 1. scan ---------------------------------------------------------------------------
    images, removed = [], []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() in EXTS:
            images.append(p)
        else:
            removed.append((str(p), "", "not_an_image"))
    print(f"Found {len(images)} image files under {root}")

    # 2. validate + fingerprint ----------------------------------------------------------
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        infos = list(pool.map(inspect_image, [str(p) for p in images], chunksize=64))

    raw_counts, valid = Counter(), []
    for info in infos:
        parent = Path(info["path"]).parent
        if parent.resolve() == root.resolve():
            removed.append((info["path"], "", "no_class_folder"))
            continue
        info["cls"] = parent.name
        raw_counts[info["cls"]] += 1
        if info["ok"]:
            valid.append(info)
        else:
            removed.append((info["path"], info["cls"], info["reason"]))

    # 3. exact duplicates ----------------------------------------------------------------
    valid.sort(key=lambda i: (len(Path(i["path"]).parts), i["path"]))   # prefer shallow paths
    by_md5 = defaultdict(list)
    for info in valid:
        by_md5[info["md5"]].append(info)
    unique = []
    for group in by_md5.values():
        if len({g["cls"] for g in group}) > 1:
            removed += [(g["path"], g["cls"], "conflicting_label_duplicate") for g in group]
            continue
        unique.append(group[0])
        removed += [(g["path"], g["cls"], "exact_duplicate") for g in group[1:]]
    unique.sort(key=lambda i: i["path"])

    # 4. near duplicates -----------------------------------------------------------------
    cross = []
    if args.near_dup_dist > 0:
        unique, cross = drop_near_duplicates(unique, args.near_dup_dist, removed)

    # 5. rare classes --------------------------------------------------------------------
    counts = Counter(i["cls"] for i in unique)
    rare = {c for c, n in counts.items() if n < args.min_per_class}
    if rare:
        removed += [(i["path"], i["cls"], "class_too_small") for i in unique if i["cls"] in rare]
        unique = [i for i in unique if i["cls"] not in rare]
        print(f"Dropped classes with < {args.min_per_class} images: {sorted(rare)}")
    if not unique:
        raise SystemExit("No images left after cleaning.")

    # 6. stratified split + write ---------------------------------------------------------
    by_path = {i["path"]: i for i in unique}
    paths = np.array([i["path"] for i in unique])
    labels = np.array([i["cls"] for i in unique])
    tr_p, tmp_p, tr_y, tmp_y = train_test_split(paths, labels, test_size=0.30,
                                                stratify=labels, random_state=args.seed)
    va_p, te_p, va_y, te_y = train_test_split(tmp_p, tmp_y, test_size=0.50,
                                              stratify=tmp_y, random_state=args.seed)
    split_counts = {c: Counter() for c in sorted(set(labels))}
    converted = 0
    for split, ps, ys in (("train", tr_p, tr_y), ("val", va_p, va_y), ("test", te_p, te_y)):
        for p, c in zip(ps, ys):
            info = by_path[p]
            dest = out / split / c / f"{Path(p).stem}_{info['md5'][:8]}.jpg"
            converted += save_clean(info, dest)
            split_counts[c][split] += 1

    # 7. reports -------------------------------------------------------------------------
    clean_counts = Counter(labels.tolist())
    rows = [[c, raw_counts[c], clean_counts.get(c, 0), split_counts.get(c, Counter())["train"],
             split_counts.get(c, Counter())["val"], split_counts.get(c, Counter())["test"]]
            for c in sorted(raw_counts)]
    with open(report_dir / "class_distribution.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "raw", "clean", "train", "val", "test"])
        w.writerows(rows)
    with open(report_dir / "removed_files.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "class", "reason"])
        w.writerows(removed)
    if cross:
        with open(report_dir / "cross_class_near_duplicates.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "class", "similar_to", "its_class"])
            w.writerows(cross)
    plot_distribution(rows, report_dir / "class_distribution.png")

    kept_counts = [r[2] for r in rows if r[2] > 0]
    report = {
        "image_files_found": len(images),
        "images_kept": int(len(unique)),
        "images_removed": len([r for r in removed if r[2] != "not_an_image"]),
        "removed_by_reason": dict(Counter(r[2] for r in removed)),
        "classes_kept": len(kept_counts),
        "imbalance_ratio_max_over_min": round(max(kept_counts) / min(kept_counts), 2),
        "split_sizes": {"train": int(len(tr_p)), "val": int(len(va_p)), "test": int(len(te_p))},
        "converted_or_resized_files": converted,
        "cross_class_near_duplicate_pairs_not_removed": len(cross),
        "near_dup_max_hamming_distance": args.near_dup_dist,
    }
    (report_dir / "cleaning_report.json").write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    print(f"\nClean dataset written to {out}/ (train/val/test). Reports in {report_dir}/")
    if report["imbalance_ratio_max_over_min"] > 5:
        print("Note: classes are imbalanced; add --class-weights when training.")


if __name__ == "__main__":
    main()
