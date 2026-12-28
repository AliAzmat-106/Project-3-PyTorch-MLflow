"""Flask dashboard + API for Vercel. No PyTorch dependency at runtime."""
import json
from pathlib import Path
from flask import Flask, jsonify, render_template, request
from predict_runtime import MODEL_PATH, predict_price

ROOT = Path(__file__).resolve().parent
REPORT_PATH = ROOT / "artifacts" / "metrics.json"
app = Flask(__name__, template_folder=str(ROOT / "templates"),
            static_folder=str(ROOT / "public" / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/metrics")
def metrics():
    if not MODEL_PATH.exists() or not REPORT_PATH.exists():
        return jsonify({"ready": False, "message": "Model artifacts are unavailable."}), 503
    try:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        return jsonify({"ready": True, **report})
    except (OSError, ValueError):
        return jsonify({"ready": False, "message": "Evaluation results could not be read."}), 503


@app.post("/api/predict")
def predict():
    try:
        return jsonify(predict_price(request.get_json(silent=True)))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_ready": MODEL_PATH.exists() and REPORT_PATH.exists()})


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Request too large."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8001, debug=False)
