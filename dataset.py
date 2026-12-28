"""Load California Housing and prepare reproducible, leakage-free splits."""
from dataclasses import dataclass
import numpy as np
import torch
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from config import DATA_DIR, FEATURES, SEED


@dataclass
class HousingData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    raw_test: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    bounds: dict

    def loaders(self, batch_size=128, seed=SEED):
        train = TensorDataset(torch.from_numpy(self.x_train),
                              torch.from_numpy(self.y_train))
        val = TensorDataset(torch.from_numpy(self.x_val),
                            torch.from_numpy(self.y_val))
        return (
            DataLoader(train, batch_size=batch_size, shuffle=True,
                       generator=torch.Generator().manual_seed(seed)),
            DataLoader(val, batch_size=batch_size, shuffle=False),
        )


def prepare_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    housing = fetch_california_housing(data_home=str(DATA_DIR))
    if list(housing.feature_names) != FEATURES:
        raise ValueError("Unexpected dataset feature order.")
    x = housing.data.astype(np.float32)
    y = housing.target.astype(np.float32).reshape(-1, 1)

    # 70% training, 15% validation, 15% final testing.
    x_train, x_rest, y_train, y_rest = train_test_split(
        x, y, test_size=0.30, random_state=SEED
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.50, random_state=SEED
    )
    # Learn scaling only from the training set, not validation or test.
    scaler = StandardScaler().fit(x_train)
    bounds = {
        name: [float(x_train[:, i].min()), float(x_train[:, i].max())]
        for i, name in enumerate(FEATURES)
    }
    return HousingData(
        scaler.transform(x_train).astype(np.float32), y_train,
        scaler.transform(x_val).astype(np.float32), y_val,
        scaler.transform(x_test).astype(np.float32), y_test,
        x_test, scaler.mean_.astype(np.float32),
        scaler.scale_.astype(np.float32), bounds
    )


if __name__ == "__main__":
    data = prepare_data()
    print("California Housing loaded successfully.")
    print("Train:", data.x_train.shape)
    print("Validation:", data.x_val.shape)
    print("Test:", data.x_test.shape)
    print("Features:", ", ".join(FEATURES))
    print("Target units: $100,000 (historical median block-group values)")
