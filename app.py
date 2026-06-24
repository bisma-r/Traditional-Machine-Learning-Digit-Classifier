"""Flask web app for the MNIST traditional-ML classifier comparison.

Routes
------
GET  /              landing page with drawing canvas and live predictions
GET  /results       dashboard with metrics table, comparison plot and CMs
POST /api/predict   accepts a base64 PNG, returns predictions from all 5 models
"""
from __future__ import annotations

import base64
import io
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parent
SRC = PROJECT / "src"
sys.path.insert(0, str(SRC))

from feature_extraction import hog_features  # noqa: E402

MODELS_DIR = PROJECT / "saved_models"
RESULTS = PROJECT / "results"
FIGURES = RESULTS / "figures"

MODEL_NAMES = ["SVM", "RandomForest", "KNN", "NaiveBayes", "XGBoost"]


def load_artifacts():
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    models = {name: joblib.load(MODELS_DIR / f"{name}.joblib")
              for name in MODEL_NAMES}
    return scaler, models


SCALER, MODELS = load_artifacts()


# ---------------------------------------------------------------------------
# image preprocessing
# ---------------------------------------------------------------------------
def b64_png_to_mnist(b64: str) -> np.ndarray:
    """Convert a base64 PNG (canvas drawing) to a 28x28 MNIST-style image."""
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("RGBA")

    # The canvas sends RGBA where the user's strokes are opaque pixels on a
    # transparent background. Composite onto black so the digit becomes
    # white-on-black (MNIST convention).
    bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
    composed = Image.alpha_composite(bg, img).convert("L")
    arr = np.asarray(composed, dtype=np.uint8)

    # Crop to the ink bounding box, pad to square, resize to 20x20, then
    # paste centered into a 28x28 canvas — the same pre-processing LeCun
    # used to build the original MNIST set.
    ys, xs = np.where(arr > 20)
    if len(xs) == 0:
        return np.zeros((28, 28), dtype=np.uint8)

    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    crop = Image.fromarray(arr[y0:y1, x0:x1])

    h, w = crop.size[1], crop.size[0]
    side = max(h, w)
    square = Image.new("L", (side, side), 0)
    square.paste(crop, ((side - w) // 2, (side - h) // 2))

    digit20 = square.resize((20, 20), Image.LANCZOS)
    canvas28 = Image.new("L", (28, 28), 0)
    canvas28.paste(digit20, (4, 4))

    return np.asarray(canvas28, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__, static_folder="static", template_folder="templates")


@app.route("/")
def index():
    return render_template("index.html", models=MODEL_NAMES)


@app.route("/results")
def results_page():
    df = pd.read_csv(RESULTS / "metrics.csv")
    df = df.sort_values("Accuracy", ascending=False).reset_index(drop=True)
    rows = df.to_dict(orient="records")
    return render_template("results.html",
                           rows=rows,
                           models=MODEL_NAMES)


@app.route("/figures/<path:filename>")
def figure_file(filename):
    return send_from_directory(FIGURES, filename)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    b64 = payload.get("image")
    if not b64:
        return jsonify({"error": "no image"}), 400

    img28 = b64_png_to_mnist(b64)
    feat = hog_features(img28[np.newaxis, :, :])
    feat_s = SCALER.transform(feat)

    results = []
    for name in MODEL_NAMES:
        clf = MODELS[name]
        t0 = time.time()
        pred = int(clf.predict(feat_s)[0])
        ms = (time.time() - t0) * 1000.0
        probs = None
        if hasattr(clf, "predict_proba"):
            try:
                probs = clf.predict_proba(feat_s)[0].astype(float).tolist()
            except Exception:
                probs = None
        results.append({
            "model": name,
            "prediction": pred,
            "probabilities": probs,
            "ms": round(ms, 2),
        })

    # also return the pre-processed 28x28 image as base64 for display
    buf = io.BytesIO()
    Image.fromarray(img28).save(buf, format="PNG")
    preview = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    return jsonify({"results": results, "preview": preview})


if __name__ == "__main__":
    print("Starting MNIST ML demo on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
