import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    GlobalAveragePooling2D,
    Dense,
    Dropout,
)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.preprocessing import build_generators, save_class_names


def build_model(
    input_shape=(48, 48, 1),
    num_classes: int = 7,
    learning_rate: float = 1e-3,
    label_smoothing: float = 0.1,
) -> tf.keras.Model:
    model = Sequential(
        [
            Input(shape=input_shape),
            Conv2D(32, (3, 3), padding="same", activation="relu"),
            BatchNormalization(),
            Conv2D(32, (3, 3), padding="same", activation="relu"),
            MaxPooling2D((2, 2)),
            Dropout(0.3),  # Increased from 0.25 to reduce overfitting
            Conv2D(64, (3, 3), padding="same", activation="relu"),
            BatchNormalization(),
            Conv2D(64, (3, 3), padding="same", activation="relu"),
            MaxPooling2D((2, 2)),
            Dropout(0.3),  # Increased from 0.25 to reduce overfitting
            Conv2D(128, (3, 3), padding="same", activation="relu"),
            BatchNormalization(),
            Conv2D(128, (3, 3), padding="same", activation="relu"),
            MaxPooling2D((2, 2)),
            Dropout(0.4),  # Increased from 0.3 to reduce overfitting
            Conv2D(256, (3, 3), padding="same", activation="relu"),
            BatchNormalization(),
            GlobalAveragePooling2D(),
            Dense(256, activation="relu", kernel_regularizer=l2(1e-4)),
            Dropout(0.6),  # Increased from 0.5 to reduce overfitting before output
            Dense(num_classes, activation="softmax"),
        ]
    )
    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss=loss_fn, metrics=["accuracy"])
    return model


def get_class_weights(train_gen) -> dict:
    """Compute class weights to reduce impact of class imbalance."""
    classes = np.unique(train_gen.classes)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=train_gen.classes)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def plot_training_curves(history, out_path: str) -> None:
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="val")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def evaluate_model(model, data_gen, class_names, results_dir: str, prefix: str) -> None:
    data_gen.reset()
    y_true = data_gen.classes
    y_pred_probs = model.predict(data_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    cm = confusion_matrix(y_true, y_pred)

    os.makedirs(results_dir, exist_ok=True)
    report_path = os.path.join(results_dir, f"classification_report_{prefix}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(str(report))

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix ({prefix})")
    cm_path = os.path.join(results_dir, f"confusion_matrix_{prefix}.png")
    plt.tight_layout()
    plt.savefig(cm_path)
    plt.close()

    preds_path = os.path.join(results_dir, f"predictions_{prefix}.csv")
    with open(preds_path, "w", encoding="utf-8") as f:
        f.write("true_label,pred_label\n")
        for t, p in zip(y_true, y_pred):
            f.write(f"{class_names[t]},{class_names[p]}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FER2013 emotion recognition model.")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/processed_data",
        help="Path to dataset root (supports train/test folders or flat class folders).",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--model_dir", type=str, default="models")
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        raise FileNotFoundError(f"Dataset not found: {args.data_dir}")

    train_gen, val_gen, test_gen, class_names = build_generators(
        args.data_dir,
        batch_size=args.batch_size,
        val_split=args.val_split,
        augment=True,
    )

    save_class_names(class_names, args.model_dir)

    model = build_model(
        num_classes=len(class_names),
        learning_rate=args.learning_rate,
        label_smoothing=args.label_smoothing,
    )

    class_weights = get_class_weights(train_gen)

    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    checkpoint_path = os.path.join(args.model_dir, "emotion_model.h5")
    callbacks = [
        EarlyStopping(
            monitor="val_loss",  # Changed from val_accuracy to val_loss for better overfitting detection
            patience=15,  # Increased from 10 to allow more training time
            restore_best_weights=True,
            min_delta=1e-4,  # Minimum change to qualify as improvement
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,  # Increased from 3 to allow more patience before reducing LR
            min_lr=1e-6,
            verbose=1,
        ),
        ModelCheckpoint(
            checkpoint_path,
            monitor="val_loss",  # Changed from val_accuracy to val_loss
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    curves_path = os.path.join(args.results_dir, "training_curves.png")
    plot_training_curves(history, curves_path)

    if test_gen is not None:
        evaluate_model(model, test_gen, class_names, args.results_dir, prefix="test")
    else:
        evaluate_model(model, val_gen, class_names, args.results_dir, prefix="val")


if __name__ == "__main__":
    main()
