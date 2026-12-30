#!/usr/bin/env python3
"""Export a trained LeafGuard model as leafguard.keras."""

import argparse
from pathlib import Path

import keras
from keras import layers


CLASSES = ["Apple Scab", "Corn Common Rust", "Tomato Late Blight", "Healthy"]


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="A .keras model or .weights.h5 file")
    parser.add_argument("--output", default="leafguard.keras")
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output)
    if not source.is_file():
        raise SystemExit(f"Source not found: {source}")

    if source.suffix == ".keras":
        model = keras.saving.load_model(str(source), compile=False)
    else:
        model = build_flat_model()
        status = model.load_weights(str(source))
        unmatched = getattr(status, "unmatched", ())
        if unmatched:
            raise SystemExit(
                f"Weights export failed: {len(unmatched)} unmatched objects: "
                f"{', '.join(map(str, unmatched[:10]))}"
            )

    if model.output_shape[-1] != len(CLASSES):
        raise SystemExit(
            f"Model output count is {model.output_shape[-1]}, expected {len(CLASSES)}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output))
    print(f"Saved {output} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
