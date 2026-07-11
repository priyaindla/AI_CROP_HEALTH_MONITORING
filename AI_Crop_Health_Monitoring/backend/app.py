"""
app.py
------
Flask REST API for the AI-Based Crop Health Monitoring System.

Endpoints:
    GET  /                    -> serves the frontend (index.html)
    GET  /api/health          -> service liveness check
    POST /api/predict         -> upload a leaf image, get diagnosis
    GET  /api/history         -> list recent predictions (session-less, file-based demo log)
    GET  /uploads/<filename>  -> serve a previously uploaded image

Run:
    python app.py

Then open http://127.0.0.1:5000 in your browser — the frontend and
backend are now served from the same Flask app / same port.
"""

import os
import json
import uuid
from datetime import datetime

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from config import Config, BASE_DIR
from utils.preprocessing import allowed_file, load_image_from_bytes
from model.model_utils import predict as run_prediction

# The frontend/ folder lives one directory up from backend/
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
app.config.from_object(Config)
CORS(app)

HISTORY_LOG = os.path.join(Config.UPLOAD_FOLDER, "history.json")


@app.route("/")
def serve_frontend():
    return send_from_directory(app.static_folder, "index.html")


def _load_history():
    if os.path.exists(HISTORY_LOG):
        with open(HISTORY_LOG, "r") as f:
            return json.load(f)
    return []


def _append_history(entry: dict):
    history = _load_history()
    history.insert(0, entry)
    history = history[:50]  # keep it bounded for a demo log
    with open(HISTORY_LOG, "w") as f:
        json.dump(history, f, indent=2)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "crop-health-monitoring-api"})


@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file included in the request (field name 'image')."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename, Config.ALLOWED_EXTENSIONS):
        return jsonify({"error": f"Unsupported file type. Allowed: {sorted(Config.ALLOWED_EXTENSIONS)}"}), 400

    crop_hint = request.form.get("crop_type", "unspecified")

    file_bytes = file.read()
    if len(file_bytes) > Config.MAX_CONTENT_LENGTH:
        return jsonify({"error": "File too large. Max size is 8MB."}), 400

    try:
        image = load_image_from_bytes(file_bytes)
    except Exception:
        return jsonify({"error": "Could not read image. Please upload a valid JPG/PNG/WEBP file."}), 400

    # Persist the uploaded image for the demo history/audit trail
    ext = file.filename.rsplit(".", 1)[1].lower()
    saved_name = f"{uuid.uuid4().hex}.{ext}"
    saved_path = os.path.join(Config.UPLOAD_FOLDER, saved_name)
    image.save(saved_path)

    result = run_prediction(image, Config)

    response = {
        "id": saved_name,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "crop_hint": crop_hint,
        "image_url": f"/uploads/{saved_name}",
        **result,
    }

    _append_history({
        "id": saved_name,
        "timestamp": response["timestamp"],
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "image_url": response["image_url"],
        "severity": result["diagnosis"]["severity"],
    })

    return jsonify(response), 200


@app.route("/api/history", methods=["GET"])
def history():
    return jsonify(_load_history())


@app.route("/uploads/<path:filename>", methods=["GET"])
def uploaded_file(filename):
    return send_from_directory(Config.UPLOAD_FOLDER, filename)


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File too large. Max size is 8MB."}), 413


if __name__ == "__main__":
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)