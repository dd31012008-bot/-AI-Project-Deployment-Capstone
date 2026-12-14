# Week 4: AI Project Deployment & Capstone

An end-to-end machine-learning classification project with preprocessing, model training, evaluation, Joblib serialization, and a Flask prediction API.

## Project structure
- `data/sample_data.csv` — synthetic example dataset (1,200 rows, 8 numeric features, binary target).
- `train_model.py` — reproducible training/evaluation pipeline.
- `models/model.joblib` — serialized scikit-learn pipeline (imputation + scaling + Random Forest).
- `models/metrics.json` — hold-out test metrics from the included dataset.
- `models/feature_names.json` — exact feature schema expected by the API.
- `app.py` — Flask API with `/`, `/health`, and `/predict` endpoints.
- `Procfile` — Gunicorn start command for common Python hosting platforms.

## Run locally
Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
python app.py
```

Open `http://127.0.0.1:5000/health`.

## Test a prediction
Send a POST request to `http://127.0.0.1:5000/predict` with all eight feature names and numeric values. For example:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {
    "feature_1": 0.1, "feature_2": -0.2,
    "feature_3": 0.3, "feature_4": 0.4,
    "feature_5": -0.5, "feature_6": 0.6,
    "feature_7": 0.7, "feature_8": -0.8
  }}'
```

The API validates the input schema and returns a predicted class and estimated probability for class 1. The feature values above are only an example request, not meaningful real-world measurements.

## Deployment outline
1. Push the project folder to a GitHub repository.
2. Create a Python web service on a hosting provider that supports Flask/Gunicorn.
3. Set the build/install command to `pip install -r requirements.txt`.
4. Set the start command to `gunicorn app:app`.
5. Deploy and test `/health`, then send a valid JSON request to `/predict`.
6. Add the live service URL to this README after deployment.

This repository includes deployment configuration, but it has **not** been published to a public hosting service from this workspace. A live URL must be created using your own hosting account.

## Example test metrics
{
  "accuracy": 0.9,
  "precision": 0.9082,
  "recall": 0.8558,
  "f1_score": 0.8812,
  "roc_auc": 0.9505,
  "confusion_matrix": [
    [
      127,
      9
    ],
    [
      15,
      89
    ]
  ]
}

## Important note
The included dataset is synthetic and intended for learning and demonstration. The predicted class labels do not represent a real medical, financial, or operational decision. Replace the sample dataset and retrain/validate the model before any real-world use.
