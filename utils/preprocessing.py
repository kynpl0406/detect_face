import json
import os
from typing import Tuple, Optional, List

import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing.image import DirectoryIterator


DEFAULT_EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
]


def resolve_data_dirs(base_dir: str) -> Tuple[str, Optional[str]]:
    """Resolve train and test directories from a base dataset directory."""
    train_dir = base_dir
    test_dir = None

    candidate_train = os.path.join(base_dir, "train")
    candidate_test = os.path.join(base_dir, "test")

    if os.path.isdir(candidate_train):
        train_dir = candidate_train

    if os.path.isdir(candidate_test):
        test_dir = candidate_test

    return train_dir, test_dir


def build_generators(
    data_dir: str,
    img_size: Tuple[int, int] = (48, 48),
    batch_size: int = 64,
    val_split: float = 0.2,
    augment: bool = True,
) -> Tuple[DirectoryIterator, DirectoryIterator, Optional[DirectoryIterator], List[str]]:
    """Create train/val/test generators with augmentation and normalization."""
    train_dir, test_dir = resolve_data_dirs(data_dir)

    if augment:
        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255.0,
            validation_split=val_split,
            rotation_range=20,
            zoom_range=0.2,
            horizontal_flip=True,
            width_shift_range=0.1,
            height_shift_range=0.1,
        )
    else:
        train_datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=val_split)

    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=val_split)

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=batch_size,
        subset="training",
        shuffle=True,
    )

    val_gen = val_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=batch_size,
        subset="validation",
        shuffle=False,
    )

    test_gen = None
    if test_dir is not None:
        test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
        test_gen = test_datagen.flow_from_directory(
            test_dir,
            target_size=img_size,
            color_mode="grayscale",
            class_mode="categorical",
            batch_size=batch_size,
            shuffle=False,
        )

    class_names = [name for name, idx in sorted(train_gen.class_indices.items(), key=lambda x: x[1])]

    return train_gen, val_gen, test_gen, class_names


def preprocess_face(frame: np.ndarray, img_size: Tuple[int, int] = (48, 48)) -> np.ndarray:
    """Convert BGR face ROI to normalized grayscale tensor for inference."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, img_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype("float32") / 255.0
    return normalized.reshape(1, img_size[0], img_size[1], 1)


def save_class_names(class_names: List[str], model_dir: str) -> str:
    """Persist class names alongside the trained model for consistent labels."""
    os.makedirs(model_dir, exist_ok=True)
    out_path = os.path.join(model_dir, "labels.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=True, indent=2)
    return out_path


def load_class_names(model_dir: str) -> List[str]:
    """Load class names if saved, otherwise fall back to default order."""
    path = os.path.join(model_dir, "labels.json")
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_EMOTIONS
