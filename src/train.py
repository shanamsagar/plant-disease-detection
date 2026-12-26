"""Train a baseline CNN or a transfer-learning model, fine-tune it, and save it.

Examples
    python src/train.py --data-dir data/PlantVillage --model baseline --epochs 15
    python src/train.py --data-dir data/PlantVillage --model efficientnetb0
    python src/train.py --data-dir data/PlantVillage --model resnet50 --save-h5
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

import preprocess as pp

BACKBONES = {
    "resnet50": (keras.applications.ResNet50, pp.ResNetPreprocess),
    "efficientnetb0": (keras.applications.EfficientNetB0, pp.passthrough),
    "mobilenetv2": (keras.applications.MobileNetV2, pp.scale_minus1_1),
    # VGG16 uses the same BGR/mean-subtraction input as ResNet50 (Keras "caffe" mode)
    "vgg16": (keras.applications.VGG16, pp.ResNetPreprocess),
}
DEFAULT_UNFREEZE = {"vgg16": 8}   # VGG16 has only 19 layers; others fine-tune the last 40


def build_model(name, num_classes, weights="imagenet"):
    inputs = keras.Input((*pp.IMG_SIZE, 3), name="image")
    x = pp.build_augmentation()(inputs)

    if name == "baseline":
        x = pp.scale_01()(x)
        for filters in (32, 64, 128, 256):
            x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D()(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.4)(x)
        base = None
    else:
        base_cls, prep = BACKBONES[name]
        base = base_cls(include_top=False, weights=None if weights == "none" else "imagenet",
                        input_shape=(*pp.IMG_SIZE, 3))
        base.trainable = False                      # phase 1: frozen
        x = prep()(x)
        x = base(x, training=False)                 # keep BatchNorm in inference mode
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name=name), base


def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])


def callbacks(ckpt_path):
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
        keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_loss",
                                        save_best_only=True),
    ]


def unfreeze_top(base, n_layers):
    """Phase 2: unfreeze the last n layers, but keep BatchNorm layers frozen."""
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def export_inference_model(model):
    """Copy of the model without augmentation layers or optimizer state.

    Smaller (the training model's file is ~2x larger because of Adam state), faster to
    load, deterministic, and it can also be written as legacy .h5. Weights are shared."""
    inp = keras.Input((*pp.IMG_SIZE, 3), name="image")
    x = inp
    for layer in model.layers:
        if isinstance(layer, layers.InputLayer) or layer.name == "augmentation":
            continue
        x = layer(x)
    return keras.Model(inp, x, name=model.name)


def merge(h1, h2):
    out = {}
    for h in (h1, h2):
        if h is None:
            continue
        for k, v in h.history.items():
            out.setdefault(k, []).extend(float(i) for i in v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model", default="efficientnetb0",
                    choices=["baseline", *BACKBONES])
    ap.add_argument("--epochs", type=int, default=8, help="frozen-base epochs")
    ap.add_argument("--finetune-epochs", type=int, default=8)
    ap.add_argument("--unfreeze-layers", type=int, default=None,
                    help="layers of the backbone to fine-tune (default 40, VGG16 8)")
    ap.add_argument("--batch-size", type=int, default=pp.BATCH_SIZE)
    ap.add_argument("--weights", default="imagenet", choices=["imagenet", "none"],
                    help="use 'none' only for smoke tests without downloading weights")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--finetune-lr", type=float, default=1e-5)
    ap.add_argument("--class-weights", action="store_true",
                    help="reweight loss if classes are imbalanced")
    ap.add_argument("--save-h5", action="store_true", help="also write legacy .h5")
    ap.add_argument("--model-dir", default="models")
    args = ap.parse_args()

    keras.utils.set_random_seed(pp.SEED)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    data = pp.build_datasets(args.data_dir, args.batch_size)
    class_names = data["class_names"]
    pp.save_splits(data["splits"], class_names, model_dir)
    print(f"{len(class_names)} classes | train/val/test batches: "
          f"{len(data['train'])}/{len(data['val'])}/{len(data['test'])}")

    cw = None
    if args.class_weights:
        w = compute_class_weight("balanced", classes=np.arange(len(class_names)),
                                 y=data["train_labels"])
        cw = dict(enumerate(w))

    model, base = build_model(args.model, len(class_names), args.weights)
    ckpt = str(model_dir / f"{args.model}_best.keras")

    # Phase 1: train head (or the whole baseline CNN)
    compile_model(model, args.lr)
    t0 = time.time()
    h1 = model.fit(data["train"], validation_data=data["val"], epochs=args.epochs,
                   class_weight=cw, callbacks=callbacks(ckpt))

    # Phase 2: fine-tune top of the backbone at a low learning rate
    h2 = None
    if base is not None and args.finetune_epochs > 0:
        unfreeze_top(base, args.unfreeze_layers or DEFAULT_UNFREEZE.get(args.model, 40))
        compile_model(model, args.finetune_lr)    # must recompile after changing trainable
        h2 = model.fit(data["train"], validation_data=data["val"],
                       epochs=args.finetune_epochs, class_weight=cw,
                       callbacks=callbacks(ckpt))
    train_minutes = (time.time() - t0) / 60

    if Path(ckpt).exists():
        model.load_weights(ckpt)          # make sure we keep the best epoch, not the last
    test_loss, test_acc = model.evaluate(data["test"])
    print(f"\nTest accuracy: {test_acc:.4f} | test loss: {test_loss:.4f}")

    export = export_inference_model(model)
    export.save(model_dir / f"{args.model}.keras")
    if args.save_h5:
        export.save(model_dir / f"{args.model}.h5")
    Path(ckpt).unlink(missing_ok=True)    # training checkpoint (with optimizer) is no longer needed
    (model_dir / "class_names.json").write_text(json.dumps(class_names, indent=2))
    Path("outputs", f"{args.model}_history.json").write_text(json.dumps({
        "history": merge(h1, h2),
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "train_minutes": train_minutes,
        "params": model.count_params(),
    }, indent=2))
    print(f"Saved inference model to {model_dir}/{args.model}.keras "
          f"({train_minutes:.1f} min of training)")


if __name__ == "__main__":
    main()
