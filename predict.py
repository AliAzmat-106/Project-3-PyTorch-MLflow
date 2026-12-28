"""Reusable inference and input validation for the console and Flask."""
import json
import math
from functools import lru_cache
import torch
from config import FEATURES, MODEL_PATH
from model import build_predictor

EXAMPLE = {
    "MedInc": 4.5, "HouseAge": 30, "AveRooms": 5.5,
    "AveBedrms": 1.1, "Population": 1200, "AveOccup": 3,
    "Latitude": 34.05, "Longitude": -118.25,
}

LIMITS = {
    "MedInc": (0.01, 30), "HouseAge": (1, 52), "AveRooms": (0.1, 150),
    "AveBedrms": (0.1, 40), "Population": (1, 40000),
    "AveOccup": (0.1, 1500), "Latitude": (32.5, 42.1),
    "Longitude": (-124.5, -114.0),
}


def validate_features(values):
    if not isinstance(values, dict):
        raise ValueError("Send a JSON object with the eight housing features.")
    features = []
    for name in FEATURES:
        try:
            raw = values[name]
            if isinstance(raw, bool):
                raise ValueError()
            value = float(raw)
        except (KeyError, ValueError, TypeError, OverflowError):
            raise ValueError(f"{name}: enter a valid number.") from None
        low, high = LIMITS[name]
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name}: enter a number between {low} and {high}.")
        features.append(value)
    if features[3] > features[2]:
        raise ValueError("Average bedrooms cannot exceed average rooms.")
    if not features[4].is_integer():
        raise ValueError("Population must be a whole number.")
    return features


@lru_cache(maxsize=1)
def load_predictor():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No trained model found. Run python run_project.py first.")
    # Only load trusted project checkpoints; weights_only avoids arbitrary pickled code.
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    return build_predictor(checkpoint), checkpoint["bounds"]


def predict_price(values):
    features = validate_features(values)
    model, bounds = load_predictor()
    warnings = [
        name for name, value in zip(FEATURES, features)
        if not bounds[name][0] <= value <= bounds[name][1]
    ]
    with torch.inference_mode():
        price = model(torch.tensor([features], dtype=torch.float32)).item()
    if not math.isfinite(price):
        raise ValueError("Prediction was not finite. Check the entered features.")
    return {
        "price": round(price, 2),
        "currency": "USD",
        "outside_training_range": warnings,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", help="JSON object of all eight raw features")
    args = parser.parse_args()
    values = json.loads(args.features) if args.features else EXAMPLE
    result = predict_price(values)
    print(f"Estimated historical median value: ${result['price']:,.2f}")
    if result["outside_training_range"]:
        print("Outside training range:", ", ".join(result["outside_training_range"]))
