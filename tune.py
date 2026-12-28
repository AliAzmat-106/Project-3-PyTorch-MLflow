"""Search for useful hyperparameters with Optuna and track every trial."""
import argparse
import mlflow
import optuna
import torch
from config import BEST_TRIAL_PATH, SEED, setup_tracking
from dataset import prepare_data
from train import fit_model


def tune_model(data=None, trials=5, epochs=20):
    if data is None:
        data = prepare_data()
    setup_tracking()
    if BEST_TRIAL_PATH.exists():
        BEST_TRIAL_PATH.unlink()
    best_rmse = float("inf")

    def objective(trial):
        nonlocal best_rmse
        params = {
            "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128]),
            "dropout": trial.suggest_categorical("dropout", [0.0, 0.1, 0.2]),
            "learning_rate": trial.suggest_float("learning_rate", 0.0003, 0.003, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
            "epochs": epochs,
        }
        with mlflow.start_run(run_name=f"Trial-{trial.number + 1}", nested=True):
            mlflow.log_param("trial", trial.number + 1)
            checkpoint = fit_model(data, params, trial)
            if checkpoint["val_rmse"] < best_rmse:
                best_rmse = checkpoint["val_rmse"]
                torch.save(checkpoint, BEST_TRIAL_PATH)
            return checkpoint["val_rmse"]

    with mlflow.start_run(run_name="Optuna-Search"):
        mlflow.log_params({"trials": trials, "epochs_per_trial": epochs})
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
            pruner=optuna.pruners.NopPruner(),
        )
        study.optimize(objective, n_trials=trials)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_rmse", study.best_value)
        mlflow.log_artifact(str(BEST_TRIAL_PATH), artifact_path="checkpoints")
        print("Best parameters:", study.best_params)
        print(f"Best trial validation RMSE: ${study.best_value:,.2f}")
    return torch.load(BEST_TRIAL_PATH, map_location="cpu", weights_only=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if min(args.trials, args.epochs) < 1:
        parser.error("Trials and epochs must be positive.")
    tune_model(trials=args.trials, epochs=args.epochs)
