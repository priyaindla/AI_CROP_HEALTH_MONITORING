"""
train_model.py
---------------
Trains the crop leaf disease classifier using transfer learning on
MobileNetV2. Expects a dataset organized in the standard Keras
"flow_from_directory" layout, one folder per class:

    dataset/
        train/
            Tomato___healthy/
                img001.jpg
                img002.jpg
            Tomato___Early_blight/
                ...
            Potato___Late_blight/
                ...
        val/
            Tomato___healthy/
            Tomato___Early_blight/
            ...

This structure matches the widely-used PlantVillage dataset naming
convention (Crop___Condition), which lines up with the labels used
in utils/recommendations.py.

Usage:
    python train_model.py --data_dir ../dataset --epochs 15

Outputs:
    model/crop_disease_model.h5   -> trained Keras model
    model/class_indices.json      -> {index: class_name} map used at inference time
    model/training_history.png    -> accuracy/loss curves
"""

import os
import json
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))


def build_model(num_classes: int) -> tf.keras.Model:
    """MobileNetV2 backbone (ImageNet weights, frozen) + a small classifier head.
    Transfer learning keeps training fast and accurate even on modest datasets,
    which matters for agriculture datasets that are often a few thousand images."""
    base_model = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # freeze for the initial training pass

    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def fine_tune(model, base_model, unfreeze_last_n=30):
    """Optionally unfreeze the last N layers of the backbone and continue
    training at a lower learning rate for a modest accuracy boost."""
    base_model.trainable = True
    for layer in base_model.layers[:-unfreeze_last_n]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history, fine_history=None, out_path="training_history.png"):
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    if fine_history:
        acc += fine_history.history["accuracy"]
        val_acc += fine_history.history["val_accuracy"]
        loss += fine_history.history["loss"]
        val_loss += fine_history.history["val_loss"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(acc, label="train")
    ax1.plot(val_acc, label="val")
    ax1.set_title("Accuracy")
    ax1.legend()

    ax2.plot(loss, label="train")
    ax2.plot(val_loss, label="val")
    ax2.set_title("Loss")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path)


def main():
    parser = argparse.ArgumentParser(description="Train the crop disease classifier.")
    parser.add_argument("--data_dir", type=str, default="../dataset",
                         help="Path to dataset root containing train/ and val/ subfolders")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--fine_tune_epochs", type=int, default=5)
    args = parser.parse_args()

    train_dir = os.path.join(args.data_dir, "train")
    val_dir = os.path.join(args.data_dir, "val")

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=(0.8, 1.2),
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical"
    )
    val_gen = val_datagen.flow_from_directory(
        val_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical"
    )

    num_classes = len(train_gen.class_indices)
    print(f"Detected {num_classes} classes: {train_gen.class_indices}")

    model, base_model = build_model(num_classes)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    fine_history = None
    if args.fine_tune_epochs > 0:
        model = fine_tune(model, base_model)
        fine_history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
        )

    # Save model + class index map (inverted so keys are the integer index)
    model_path = os.path.join(MODEL_DIR, "crop_disease_model.h5")
    model.save(model_path)

    class_indices = {v: k for k, v in train_gen.class_indices.items()}
    with open(os.path.join(MODEL_DIR, "class_indices.json"), "w") as f:
        json.dump(class_indices, f, indent=2)

    plot_history(history, fine_history, out_path=os.path.join(MODEL_DIR, "training_history.png"))

    print(f"\nTraining complete. Model saved to {model_path}")


if __name__ == "__main__":
    main()