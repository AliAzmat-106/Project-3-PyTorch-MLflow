"""Flask dashboard and JSON prediction API."""
import json
import os
from flask import Flask, jsonify, render_template, request
from config import MODEL_PATH, REPORT_PATH
from predict import predict_price

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/metrics")
def metrics():
    if not MODEL_PATH.exists() or not REPORT_PATH.exists():
        return jsonify({"ready": False,
                        "message": "Train the model to unlock predictions and evaluation."})
    try:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        return jsonify({"ready": True, **report})
    except (OSError, ValueError):
        return jsonify({"ready": False,
                        "message": "Evaluation results could not be read. Run evaluate.py again."}), 503


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    try:
        return jsonify(predict_price(payload))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_ready": MODEL_PATH.exists()})


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Request too large."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "8000")), debug=False)
