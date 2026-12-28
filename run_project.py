"""Run the complete ML workflow with one command."""
import argparse
from config import BEST_TRIAL_PATH
from dataset import prepare_data
from train import train_baseline
from tune import tune_model
from evaluate import finalize


def main():
    parser = argparse.ArgumentParser(description="Train, tune and export the housing model")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs per run")
    parser.add_argument("--trials", type=int, default=5, help="Optuna trials; 0 skips tuning")
    args = parser.parse_args()
    if args.epochs < 1 or args.trials < 0:
        parser.error("Epochs must be positive; trials must be nonnegative.")
    print("Preparing California Housing dataset...")
    data = prepare_data()
    print("\n=== 1/3 BASELINE ===")
    train_baseline(data, args.epochs)
    print("\n=== 2/3 HYPERPARAMETER TUNING ===")
    if args.trials:
        tune_model(data, args.trials, args.epochs)
    else:
        BEST_TRIAL_PATH.unlink(missing_ok=True)
        print("Tuning skipped.")
    print("\n=== 3/3 FINAL EVALUATION & MLFLOW LOGGING ===")
    finalize(data)
    print("\nDone! Run python app.py to open the dashboard.")


if __name__ == "__main__":
    main()
