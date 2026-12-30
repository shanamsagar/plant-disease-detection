# Plant Disease Detection

## Prepare and train with the Kaggle dataset

This project expects the PlantVillage dataset from
<https://www.kaggle.com/datasets/emmarex/plantdisease>.

1. Install the Kaggle CLI and authenticate in a browser:

   ```bash
   python -m pip install -r requirements-train.txt
   kaggle auth login
   ```

2. Download and extract the dataset:

   ```bash
   python scripts/download_kaggle_dataset.py --out-dir data/PlantVillage
   ```

3. Remove corrupt, tiny, blank, duplicate and rare-class images, then create the
   70/15/15 split:

   ```bash
   python src/clean_data.py --data-dir data/PlantVillage \
     --out-dir data/clean --overwrite --report-dir outputs
   ```

4. Train EfficientNetB0, evaluate it on the held-out test split, and export the
   inference model:

   ```bash
   python src/train.py --data-dir data/clean --model efficientnetb0 \
     --epochs 8 --finetune-epochs 8 --class-weights
   python src/evaluate.py --model models/efficientnetb0.keras
   ```

Use `models/efficientnetb0.keras` and `models/class_names.json` together. The
training script writes both files and the app rejects mismatched model/class
files at startup.

## Export the LeafGuard dashboard model

For the flat MobileNetV2 topology used by `app/app.py`, export a trained model:

```bash
python scripts/export_leafguard_model.py \
  --source models/leafguard.keras \
  --output leafguard.keras
```

If training produces weights instead of a complete model, export with:

```bash
python scripts/export_leafguard_model.py \
  --source models/best.weights.h5 \
  --output leafguard.keras
```

## Publish and configure the model

The Streamlit app downloads the model from `MODEL_URL` at startup. The trained
model is not stored in this repository; publish it as a GitHub Release asset.

1. Run [the Colab training notebook](train_on_colab.ipynb). Download both
   `best.keras` and `class_names.json` from its final download cell.
2. On the public
   [GitHub repository](https://github.com/shanamsagar/plant-disease-detection),
   create a release (for example, tagged `v1.0.0`) and attach `best.keras` as
   an asset. Publish the release, then copy the asset's direct download URL.
   It should look like
   `https://github.com/shanamsagar/plant-disease-detection/releases/download/v1.0.0/best.keras`,
   with the tag matching the release you created.
3. Ensure the matching `class_names.json` is committed at
   `models/class_names.json`. The app uses that file to map model outputs to
   class names.
4. In your app's Streamlit Community Cloud dashboard, open **Settings >
   Secrets** and add the URL you copied:

   ```toml
   MODEL_URL = "https://github.com/shanamsagar/plant-disease-detection/releases/download/v1.0.0/best.keras"
   ```

5. Save the secret and reboot the app. The first startup downloads the model;
   subsequent runs reuse the cached copy. Keep the release asset publicly
   accessible.

For local development, the app continues to use a model under `models/` by
default. Set the `MODEL_PATH` environment variable to override its local model
path; `MODEL_PATH` takes precedence over `MODEL_URL`.