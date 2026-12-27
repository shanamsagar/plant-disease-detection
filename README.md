# Plant Disease Detection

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