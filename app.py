"""Flask prediction API for the Week 4 capstone."""
from pathlib import Path
import json
import joblib
import numpy as np
from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.joblib"
FEATURE_PATH = ROOT / "models" / "feature_names.json"

app = Flask(__name__)
model = joblib.load(MODEL_PATH)
FEATURES = json.loads(FEATURE_PATH.read_text())

@app.get("/")
def home():
    return jsonify({
        "project": "Week 4 AI Project Deployment & Capstone",
        "status": "running",
        "endpoints": ["/health", "/predict"]
    })

@app.get("/health")
def health():
    return jsonify({"status": "healthy", "model_loaded": model is not None})

@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "features" not in payload:
        return jsonify({"error": "Send JSON with a 'features' object."}), 400

    values = payload["features"]
    if not isinstance(values, dict):
        return jsonify({"error": "'features' must be an object mapping feature names to numbers."}), 400

    missing = [name for name in FEATURES if name not in values]
    extra = [name for name in values if name not in FEATURES]
    if missing or extra:
        return jsonify({
            "error": "Feature names do not match the model schema.",
            "missing_features": missing,
            "unexpected_features": extra,
            "required_features": FEATURES
        }), 400

    try:
        row = [float(values[name]) for name in FEATURES]
        if not np.all(np.isfinite(row)):
            raise ValueError("Feature values must be finite numbers.")
    except (TypeError, ValueError):
        return jsonify({"error": "All feature values must be valid finite numbers."}), 400

    prediction = int(model.predict([row])[0])
    probability = float(model.predict_proba([row])[0][1])
    return jsonify({
        "prediction": prediction,
        "class_label": "class_1" if prediction == 1 else "class_0",
        "probability_class_1": round(probability, 6)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
