"""Choose a model using validation only, test it once, then log and export."""
import json
import math
import mlflow
import mlflow.pytorch
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlflow.models import infer_signature
from config import (ARTIFACT_DIR, BASELINE_PATH, BEST_TRIAL_PATH, FEATURES,
                    MODEL_PATH, REPORT_PATH, ROOT, PRICE_UNIT, setup_tracking)
from dataset import prepare_data
from model import build_predictor


def regression_metrics(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": math.sqrt(mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def finalize(data=None):
    if data is None:
        data = prepare_data()
    setup_tracking()
    candidates = []
    for path, label in [(BASELINE_PATH, "Baseline"), (BEST_TRIAL_PATH, "Optuna")]:
        if path.exists():
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            candidates.append((ckpt, label))
    if not candidates:
        raise FileNotFoundError("Run train.py (and optionally tune.py) first.")
    checkpoint, source = min(candidates, key=lambda item: item[0]["val_rmse"])
    model = build_predictor(checkpoint)
    with torch.inference_mode():
        predictions = model(torch.from_numpy(data.raw_test)).numpy().ravel()
    actual = data.y_test.ravel() * PRICE_UNIT
    scores = regression_metrics(actual, predictions)
    # Uniformly spaced, deterministic held-out points for the web scatter chart.
    points = np.linspace(0, len(actual) - 1, min(250, len(actual)), dtype=int)
    report = {
        "dataset": "California Housing (1990 census block groups)",
        "feature_names": FEATURES,
        "train_samples": len(data.x_train),
        "validation_samples": len(data.x_val),
        "test_samples": len(data.x_test),
        "scores": scores,
        "selected_model": source,
        "params": checkpoint["params"],
        "best_epoch": checkpoint["best_epoch"],
        "validation_rmse": checkpoint["val_rmse"],
        "source_run_id": checkpoint["source_run_id"],
        "history": checkpoint["history"],
        "comparison": [
            {"name": label, "val_rmse": float(ckpt["val_rmse"])}
            for ckpt, label in candidates
        ],
        "scatter": [[round(float(actual[i]), 2), round(float(predictions[i]), 2)]
                    for i in points],
    }

    with mlflow.start_run(run_name="Final-Selected-Model") as run:
        mlflow.log_params({**checkpoint["params"], "selected_model": source,
                           "source_run_id": checkpoint["source_run_id"]})
        mlflow.log_metrics({f"test_{k}": v for k, v in scores.items()})
        mlflow.log_metric("best_val_rmse", checkpoint["val_rmse"])
        example = data.raw_test[:3].astype(np.float32)
        with torch.inference_mode():
            signature = infer_signature(example, model(torch.from_numpy(example)).numpy())
        # The logged model already contains preprocessing and returns USD.
        info = mlflow.pytorch.log_model(
            model, name="house_price_model", input_example=example,
            signature=signature, code_paths=[str(ROOT / "model.py")],
            pip_requirements=[f"torch=={torch.__version__}", f"numpy=={np.__version__}"],
        )
        report["final_run_id"] = run.info.run_id
        report["model_uri"] = info.model_uri
        ARTIFACT_DIR.mkdir(exist_ok=True)
        torch.save(checkpoint, MODEL_PATH)
        REPORT_PATH.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        mlflow.log_artifact(str(MODEL_PATH), artifact_path="deployment")
        mlflow.log_artifact(str(REPORT_PATH), artifact_path="evaluation")

    print("\nFINAL TEST RESULTS")
    print("Selected:", source)
    print(f"MAE:  ${scores['mae']:,.2f}")
    print(f"RMSE: ${scores['rmse']:,.2f}")
    print(f"R²:   {scores['r2']:.4f}")
    print("MLflow model:", report["model_uri"])
    print("Web artifacts:", ARTIFACT_DIR)
    return report


if __name__ == "__main__":
    finalize()
