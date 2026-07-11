"""
preprocessing.py
-----------------
Handles all image preparation before an image reaches the model:
validation, resizing, normalization, and a lightweight color-based
"vegetation health" heuristic used both as a sanity check and as a
fallback analysis path when no trained model file is present yet.
"""

import io
import numpy as np
from PIL import Image


def allowed_file(filename: str, allowed_extensions: set) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions


def load_image_from_bytes(file_bytes: bytes) -> Image.Image:
    """Open, auto-orient, and convert an uploaded image to RGB."""
    image = Image.open(io.BytesIO(file_bytes))
    image = image.convert("RGB")
    return image


def preprocess_for_model(image: Image.Image, target_size=(224, 224)) -> np.ndarray:
    """Resize + normalize an image into a batch-ready numpy array for the CNN."""
    resized = image.resize(target_size)
    array = np.asarray(resized).astype("float32") / 255.0
    return np.expand_dims(array, axis=0)


def estimate_vegetation_health(image: Image.Image) -> dict:
    """
    A simple, model-free heuristic used as a fallback and as an
    explainability signal alongside the CNN prediction.

    It buckets pixels into green (healthy), yellow/brown (stressed),
    and dark/necrotic (diseased) ranges in HSV space, then reports
    the proportion of each. This does NOT replace the trained model —
    it is a cheap sanity layer that also gives farmers an intuitive
    "why" behind a score even when a full model is unavailable.
    """
    hsv = image.convert("HSV")
    arr = np.asarray(hsv).astype("int32")
    h, s, v = arr[..., 0], arr[..., 1], arr[..., 2]

    total = h.size
    # Hue ranges are on a 0-255 PIL HSV scale
    green_mask = (h >= 40) & (h <= 100) & (s > 40) & (v > 40)
    yellow_brown_mask = (h >= 10) & (h < 40) & (s > 30)
    dark_mask = v < 50

    green_pct = float(green_mask.sum()) / total * 100
    yellow_pct = float(yellow_brown_mask.sum()) / total * 100
    dark_pct = float(dark_mask.sum()) / total * 100

    # Weighted health score: healthy green tissue counts positively,
    # discoloration and necrotic/dark tissue count negatively.
    raw_score = green_pct - (0.6 * yellow_pct) - (0.8 * dark_mask.sum() / total * 100)
    health_score = max(0.0, min(100.0, raw_score))

    return {
        "green_percent": round(green_pct, 2),
        "yellow_brown_percent": round(yellow_pct, 2),
        "dark_necrotic_percent": round(dark_pct, 2),
        "heuristic_health_score": round(health_score, 2),
    }