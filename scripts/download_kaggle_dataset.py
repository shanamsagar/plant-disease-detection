#!/usr/bin/env python3
"""Download and extract the PlantVillage Kaggle dataset."""

import argparse
import zipfile
from pathlib import Path


DATASET = "emmarex/plantdisease"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/PlantVillage")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as error:
        raise SystemExit(
            "Install training dependencies first: python -m pip install -r requirements-train.txt"
        ) from error

    api = KaggleApi()
    api.authenticate()
    archive = out_dir.parent / "plantdisease.zip"
    print(f"Downloading {DATASET}...")
    api.dataset_download_files(DATASET, path=str(archive.parent), unzip=False)

    downloaded = archive.parent / "plantdisease.zip"
    if not downloaded.exists():
        matches = list(archive.parent.glob("*.zip"))
        if len(matches) != 1:
            raise SystemExit("Could not locate the downloaded Kaggle archive.")
        downloaded = matches[0]

    print(f"Extracting {downloaded}...")
    with zipfile.ZipFile(downloaded) as zipped:
        zipped.extractall(out_dir)
    print(f"Dataset extracted to {out_dir}")
    print("Next: python src/clean_data.py --data-dir data/PlantVillage "
          "--out-dir data/clean --overwrite")


if __name__ == "__main__":
    main()
