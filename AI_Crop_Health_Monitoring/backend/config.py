"""
config.py
---------
Central configuration for the Crop Health Monitoring backend.
Keeping all tunables in one place makes the system easy to adapt
to new datasets, model files, or deployment environments.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class Config:
    # Folders
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    MODEL_PATH = os.path.join(BASE_DIR, "model", "crop_disease_model.h5")
    CLASS_INDEX_PATH = os.path.join(BASE_DIR, "model", "class_indices.json")

    # Upload rules
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
    MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8 MB per image

    # Model input size (MobileNetV2 default)
    IMG_HEIGHT = 224
    IMG_WIDTH = 224

    # Confidence threshold below which we tell the user the result is uncertain
    CONFIDENCE_THRESHOLD = 0.55

    # Flask
    DEBUG = True
    HOST = "0.0.0.0"
    PORT = 5000


os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)