"""Lightweight inference using the exported PyTorch ANN weights."""
import json
import math
from functools import lru_cache
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "model.json"


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Export the trained model first.")
    return json.loads(MODEL_PATH.read_text(encoding="utf-8"))


def validate_features(values, model):
    if not isinstance(values, dict):
        raise ValueError("Send a JSON object with the eight housing features.")
    features = []
    for name in model["features"]:
        try:
            raw = values[name]
            if isinstance(raw, bool):
                raise ValueError()
            value = float(raw)
        except (KeyError, ValueError, TypeError, OverflowError):
            raise ValueError(f"{name}: enter a valid number.") from None
        low, high = model["limits"][name]
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name}: enter a number between {low} and {high}.")
        features.append(value)
    if features[3] > features[2]:
        raise ValueError("Average bedrooms cannot exceed average rooms.")
    if not features[4].is_integer():
        raise ValueError("Population must be a whole number.")
    return features


def forward(features, model):
    # Same inference operations as HousePriceANN + HousingPredictor.
    # Dropout is disabled during prediction, just as with PyTorch model.eval().
    x = [(v - m) / s for v, m, s in zip(features, model["mean"], model["scale"])]
    for i, layer in enumerate(model["layers"]):
        x = [bias + sum(w * v for w, v in zip(row, x))
             for row, bias in zip(layer["weight"], layer["bias"])]
        if i < len(model["layers"]) - 1:
            x = [max(0.0, v) for v in x]
    return max(0.0, x[0]) * 100_000


def predict_price(values):
    model = load_model()
    features = validate_features(values, model)
    warnings = [name for name, value in zip(model["features"], features)
                if not model["bounds"][name][0] <= value <= model["bounds"][name][1]]
    price = forward(features, model)
    if not math.isfinite(price):
        raise ValueError("Prediction was not finite. Check the entered features.")
    return {"price": round(price, 2), "currency": "USD",
            "outside_training_range": warnings}
