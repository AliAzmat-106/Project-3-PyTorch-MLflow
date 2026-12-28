# Haven — House Price Prediction

University PAI Project 3: PyTorch + MLflow, with Optuna and an original responsive Flask dashboard.

## What the project predicts

This educational regression project uses scikit-learn's **California Housing** dataset (20,640 historical census block groups, 8 numeric features). The target is median housing value in units of $100,000, converted to USD for the dashboard.

**Important:** Data comes from the 1990 census, and recorded targets are capped at about $500,000. Inputs are area averages, not individual property attributes. This is not a valuation of a current house or a live market estimate. The example inputs on the website are illustrative.

Dataset documentation: https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset

## 1. Set up on Windows

Open the extracted project files in VS Code, with `config.py`, `app.py`, etc. in the same root as your existing `.venv` (e.g. `D:\PAI 3`). Keep your existing `.git` folder if it exists. Do not copy any old Fashion-MNIST scripts into this project.

In the VS Code **PowerShell** terminal, run:
```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -c "import torch, sklearn, mlflow, optuna, flask; print('All imports successful')"
```

If execution policy blocks activation, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` once, then activate again. If you need a new environment, use `py -3.12 -m venv .venv` (Python 3.12 must be installed). An existing working Python 3.14 environment can also be used. Do not change Python if all imports work.

## 2. Train and tune

Single command (recommended for first complete run):
```powershell
python run_project.py
```

Default settings: 20 epochs for baseline and each of 5 Optuna trials, using CPU. First run downloads the dataset from scikit-learn's source mirror, so an internet connection is required. The dataset is cached in `data/california`. Training time depends on your laptop.

For a quicker initial smoke run:
```powershell
python run_project.py --epochs 3 --trials 2
```

For a full submission use the default settings (or increase epochs/trials if time allows). Running the command again creates new MLflow runs and replaces the exported final model/results. Do not repeatedly make hyperparameter decisions based on test-set scores.

You may also run the steps individually:
```powershell
python dataset.py
python model.py
python train.py
python tune.py
python evaluate.py
python predict.py
```

When finished, these files are generated:
- `work/baseline.pth` — baseline checkpoint
- `work/best_trial.pth` — best Optuna checkpoint
- `artifacts/best_model.pth` — deployable model and preprocessing
- `artifacts/metrics.json` — real test metrics, learning curve, comparison and scatter plot points
- `mlflow.db` and `mlartifacts/` — tracking and locally logged artifacts

## 3. View MLflow

Open a **new terminal**, activate the virtual environment, then run:
```powershell
.\.venv\Scripts\Activate.ps1
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://127.0.0.1:5000 in your browser. Select the experiment
`California-Housing-PyTorch`. The baseline, Optuna search, trial runs (expand parent) and final selected model are recorded. Inspect `val_rmse`, `train_rmse`, the final run's test metrics and logged model `house_price_model`.

## 4. Open the website

Open another terminal:
```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```
Open http://127.0.0.1:8000 in your browser (not VS Code Live Server). The Flask server uses port 8000 so MLflow can run simultaneously on port 5000.

Enter the eight housing features or click a sample scenario. The browser sends JSON to Flask, which normalizes the features using training statistics and predicts with the saved PyTorch model. Model metrics and charts come from the actual evaluation output. If training has not been completed, the website clearly reports that predictions are unavailable. Restart Flask after retraining to reload its cached model.

## 5. Structure

| File | Purpose |
|---|---|
| config.py | Common paths, features and tracking configuration |
| dataset.py | Load, split and standardize the dataset |
| model.py | ANN and preprocessing/inference wrapper |
| train.py | Baseline training loop and MLflow metrics |
| tune.py | Optuna trials and nested MLflow runs |
| evaluate.py | Select using validation RMSE, evaluate on test data, log full final model |
| predict.py | Validation and inference functions |
| run_project.py | One-command training, tuning and evaluation |
| app.py | Flask routes |
| templates/index.html | Responsive dashboard markup |
| static/style.css | Original visual design |
| static/script.js | Input handling, real result cards and charts |
| requirements.txt | Training and web dependencies |
| requirements-web.txt | Lightweight deployment dependencies |
| render.yaml | Suggested Render build configuration |
| tests/test_project.py | Architecture, inference, input and API smoke tests |

## 6. ML workflow and concepts

- Split: 70% train / 15% validation / 15% test (14,448 / 3,096 / 3,096).
- StandardScaler fits on training features only.
- ANN: 8 inputs → configurable hidden layer → half-size hidden layer → one continuous output.
- Loss: MSE; optimizer: Adam; training CPU; seed: 42.
- Hyperparameters: learning rate, hidden size, dropout and batch size.
- Validation RMSE (USD) selects the best epoch and candidate, including baseline.
- Report final test MAE (absolute error), RMSE (larger errors penalized), and R² (variance explained; it may be negative).
- MLflow logs an inference wrapper with embedded feature scaling and dollar output. The deployment checkpoint stores network weights, scaling statistics and observed training ranges.

The dataset's target ceiling and historical/geographic context limit model accuracy. No target-derived or live market features are added.

## 7. Test locally

```powershell
python -m unittest discover -s tests -v
```

These smoke tests use temporary randomly initialized weights solely for shape and API verification; they do not create or publish final model results.

## 8. GitHub and deployment (later)

Use GitHub Desktop for your existing repository, or clone it if its hidden Git metadata was deleted. Keep the repo source files and publish through your own account. Invite the three members and let each review, test, modify and commit their genuine assigned contributions:

1. Dataset preparation and input validation.
2. PyTorch architecture and baseline training.
3. MLflow, tuning and evaluation.
4. Flask, dashboard and documentation.

Before deploying, make sure **`artifacts/best_model.pth` and `artifacts/metrics.json` are committed**. They are intentionally not ignored. Do not commit the large virtual environment, dataset, MLflow local database/artifacts or temporary checkpoints. Save MLflow screenshots for your teacher; the local UI is not a hosted website.

For Render, the repository can use `render.yaml` or configure a Python web service manually using its build and start commands. It installs CPU-only PyTorch and Flask; training happens on your laptop, not the server. The example configuration uses Python 3.12.10. Hosting limits, pricing and available Python versions should be checked when deploying. The website URL is provided by the host only after a successful deployment.

## Teacher checklist

- [ ] Runs on your own laptop.
- [ ] Genuine contributions and commits on GitHub.
- [ ] PyTorch model trains successfully.
- [ ] Experiment runs visible in the local MLflow UI.
- [ ] Final trained model logged in MLflow.
- [ ] Live website URL with an actual model prediction.

No measured scores or deployment URL are included in this source package. Generate them by completing the above workflow.
