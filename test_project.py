"""Quick tests: do not download data, train, or log to MLflow."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
import predict
from model import HousePriceANN, build_predictor


def checkpoint():
    model = HousePriceANN()
    return {
        "state_dict": model.state_dict(),
        "params": {"hidden_size": 64, "dropout": 0.1},
        "mean": [0.0] * 8, "scale": [1.0] * 8,
        "bounds": {key: [low, high] for key, (low, high) in predict.LIMITS.items()}
    }


class ProjectTests(unittest.TestCase):
    def test_architecture(self):
        self.assertEqual(HousePriceANN()(torch.randn(5, 8)).shape, (5, 1))

    def test_inference_wrapper(self):
        predictor = build_predictor(checkpoint())
        with torch.inference_mode():
            out = predictor(torch.ones(3, 8))
        self.assertEqual(tuple(out.shape), (3, 1))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue((out >= 0).all())

    def test_validation(self):
        self.assertEqual(len(predict.validate_features(predict.EXAMPLE)), 8)
        for changes in [{"MedInc": "nan"}, {"Population": -1},
                        {"AveBedrms": 12, "AveRooms": 5}, {"Latitude": 90}]:
            with self.assertRaises(ValueError):
                predict.validate_features({**predict.EXAMPLE, **changes})

    def test_api(self):
        from app import app
        with tempfile.TemporaryDirectory() as directory:
            sample = Path(directory) / "test.pth"
            torch.save(checkpoint(), sample)
            predict.load_predictor.cache_clear()
            try:
                with patch.object(predict, "MODEL_PATH", sample):
                    client = app.test_client()
                    self.assertEqual(client.get("/").status_code, 200)
                    self.assertEqual(client.get("/health").status_code, 200)
                    response = client.post("/api/predict", json=predict.EXAMPLE)
                    self.assertEqual(response.status_code, 200)
                    self.assertIn("price", response.json)
                    self.assertEqual(client.post("/api/predict", json={}).status_code, 400)
            finally:
                predict.load_predictor.cache_clear()


if __name__ == "__main__":
    unittest.main()
