"""Train and log a baseline model; reusable by Optuna."""
import argparse
import copy
import math
import random
import numpy as np
import torch
from torch import nn
import mlflow
from config import BASELINE_PATH, SEED, PRICE_UNIT, setup_tracking
from dataset import prepare_data
from model import HousePriceANN

DEFAULTS = {
    "hidden_size": 64,
    "dropout": 0.1,
    "learning_rate": 0.001,
    "batch_size": 128,
    "epochs": 20,
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Small fully connected networks are often faster with fewer CPU threads.
    torch.set_num_threads(min(4, torch.get_num_threads()))


def validation_rmse(model, loader):
    model.eval()
    squared_error = count = 0
    with torch.no_grad():
        for x, y in loader:
            prediction = model(x).clamp_min(0)
            squared_error += ((prediction - y) ** 2).sum().item()
            count += y.numel()
    return math.sqrt(squared_error / count) * PRICE_UNIT


def fit_model(data, params, trial=None):
    """Train on CPU; keep weights from the epoch with lowest validation RMSE."""
    set_seed()
    model = HousePriceANN(params["hidden_size"], params["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    criterion = nn.MSELoss()
    train_loader, val_loader = data.loaders(params["batch_size"])
    mlflow.log_params({**params, "seed": SEED, "optimizer": "Adam",
                       "loss": "MSE", "device": "cpu", "target_unit": PRICE_UNIT})

    best_rmse = float("inf")
    best_state = None
    best_epoch = 0
    history = []

    for epoch in range(1, params["epochs"] + 1):
        model.train()
        loss_sum = count = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.numel()
            count += y.numel()

        train_loss = loss_sum / count
        val_rmse = validation_rmse(model, val_loader)
        train_rmse = math.sqrt(train_loss) * PRICE_UNIT
        if not math.isfinite(val_rmse) or not math.isfinite(train_loss):
            raise ValueError("Non-finite training metrics. Reduce the learning rate.")

        history.append({"epoch": epoch, "train_rmse": train_rmse,
                        "val_rmse": val_rmse, "train_loss": train_loss})
        mlflow.log_metrics({"train_mse_scaled": train_loss,
                            "train_rmse": train_rmse, "val_rmse": val_rmse},
                           step=epoch)

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        print(f"Epoch {epoch:02d}/{params['epochs']} | "
              f"Train RMSE ${train_rmse:,.0f} | Validation RMSE ${val_rmse:,.0f}",
              flush=True)

        if trial is not None:
            trial.report(val_rmse, step=epoch)
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()

    mlflow.log_metrics({"best_val_rmse": best_rmse, "best_epoch": best_epoch})
    return {"state_dict": best_state, "params": dict(params),
            "mean": data.mean.tolist(), "scale": data.scale.tolist(),
            "bounds": data.bounds, "val_rmse": best_rmse,
            "best_epoch": best_epoch, "history": history,
            "source_run_id": mlflow.active_run().info.run_id}


def train_baseline(data=None, epochs=20):
    if data is None:
        data = prepare_data()
    setup_tracking()
    params = {**DEFAULTS, "epochs": epochs}
    with mlflow.start_run(run_name="Baseline-ANN"):
        checkpoint = fit_model(data, params)
        torch.save(checkpoint, BASELINE_PATH)
        mlflow.log_artifact(str(BASELINE_PATH), artifact_path="checkpoints")
    print(f"Baseline validation RMSE: ${checkpoint['val_rmse']:,.2f}")
    return checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train_baseline(epochs=args.epochs)
