"""
model_utils.py
---------------
Loads the trained CNN (if available) and exposes a single `predict()`
function used by the Flask API. If no trained .h5 model is found yet
(e.g. fresh clone of the repo before running train_model.py), the
system automatically falls back to the color-heuristic analyzer in
utils/preprocessing.py so the full application still runs end-to-end
for demos, UI development, and testing.
"""

import os
import json
import numpy as np

from utils.preprocessing import preprocess_for_model, estimate_vegetation_health
from utils.recommendations import get_recommendation

_model = None
_class_indices = None
_model_load_attempted = False


def _try_load_model(model_path: str, class_index_path: str):
    """Attempt to load a Keras model + its class label map. Fails silently
    (returns None, None) if TensorFlow or the model file isn't available,
    so the rest of the app can fall back gracefully."""
    global _model_load_attempted
    _model_load_attempted = True

    if not os.path.exists(model_path):
        return None, None

    try:
        import tensorflow as tf  # imported lazily so the API can boot without TF installed
        model = tf.keras.models.load_model(model_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[model_utils] Could not load trained model ({exc}). Using fallback analyzer.")
        return None, None

    class_indices = {}
    if os.path.exists(class_index_path):
        with open(class_index_path, "r") as f:
            # saved as {"0": "Tomato___healthy", ...}
            class_indices = {int(k): v for k, v in json.load(f).items()}

    return model, class_indices


def predict(image, config):
    """
    Run inference on a PIL Image and return a structured result dict.

    Uses the trained CNN when available; otherwise falls back to the
    heuristic vegetation-health analyzer so the API remains functional.
    """
    global _model, _class_indices

    if not _model_load_attempted:
        _model, _class_indices = _try_load_model(config.MODEL_PATH, config.CLASS_INDEX_PATH)

    heuristic = estimate_vegetation_health(image)

    if _model is not None and _class_indices:
        batch = preprocess_for_model(image, target_size=(config.IMG_WIDTH, config.IMG_HEIGHT))
        preds = _model.predict(batch, verbose=0)[0]
        top_idx = int(np.argmax(preds))
        confidence = float(preds[top_idx])
        class_label = _class_indices.get(top_idx, "Unknown")

        recommendation = get_recommendation(class_label)
        is_confident = confidence >= config.CONFIDENCE_THRESHOLD

        return {
            "mode": "cnn_model",
            "predicted_class": class_label,
            "confidence": round(confidence * 100, 2),
            "is_confident": is_confident,
            "heuristic_signals": heuristic,
            "diagnosis": recommendation,
        }

    # ---- Fallback path: no trained model file present yet ----
    score = heuristic["heuristic_health_score"]
    if score >= 75:
        label, severity = "Likely Healthy", "none"
    elif score >= 50:
        label, severity = "Mild Stress Detected", "mild"
    elif score >= 25:
        label, severity = "Moderate Stress / Possible Disease", "moderate"
    else:
        label, severity = "Severe Stress / Likely Disease", "severe"

    return {
        "mode": "heuristic_fallback",
        "predicted_class": label,
        "confidence": round(score, 2),
        "is_confident": False,
        "heuristic_signals": heuristic,
        "diagnosis": {
            "display_name": label,
            "severity": severity,
            "cause": (
                "No trained model file was found at model/crop_disease_model.h5, so this result "
                "comes from a color-based heuristic, not the CNN. Run backend/model/train_model.py "
                "on a labeled dataset to enable full disease classification."
            ),
            "treatment": "Train and deploy the CNN model for precise, disease-specific treatment advice.",
            "prevention": [
                "See backend/model/train_model.py to train on the PlantVillage dataset or your own labeled images.",
            ],
        },
    }