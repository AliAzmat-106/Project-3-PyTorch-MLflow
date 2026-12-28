"""Shared paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "california"
WORK_DIR = ROOT / "work"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "best_model.pth"
REPORT_PATH = ARTIFACT_DIR / "metrics.json"
BASELINE_PATH = WORK_DIR / "baseline.pth"
BEST_TRIAL_PATH = WORK_DIR / "best_trial.pth"
EXPERIMENT = "California-Housing-PyTorch"
TRACKING_URI = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
SEED = 42
PRICE_UNIT = 100_000
FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]

def setup_tracking():
    import mlflow
    WORK_DIR.mkdir(exist_ok=True)
    ARTIFACT_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(
            EXPERIMENT, artifact_location=(ROOT / "mlartifacts").as_uri()
        )
    mlflow.set_experiment(EXPERIMENT)
