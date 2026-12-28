import mlflow
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db")

runs = mlflow.search_runs(
    experiment_names=["California-Housing-PyTorch"]
)

names = runs["tags.mlflow.runName"]

runs = runs[
    (names.eq("Baseline-ANN") | names.str.match(r"^Trial-\d+$", na=False))
    & runs["status"].eq("FINISHED")
]

results = pd.DataFrame({
    "Model": runs["tags.mlflow.runName"],
    "Hidden_Size": runs["params.hidden_size"],
    "Learning_Rate": runs["params.learning_rate"],
    "Batch_Size": runs["params.batch_size"],
    "Dropout": runs["params.dropout"],
    "Epochs": runs["params.epochs"],
    "Validation_RMSE": runs["metrics.best_val_rmse"]
})

results = results.sort_values("Validation_RMSE")
results.insert(0, "Rank", range(1, len(results) + 1))

results.to_csv("hyperparameter_results.csv", index=False)

print(results.to_string(index=False))
print("\nCSV exported successfully!")