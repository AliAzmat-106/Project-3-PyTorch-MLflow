"""A simple feed-forward PyTorch neural network for regression."""
import torch
from torch import nn


class HousePriceANN(nn.Module):
    def __init__(self, hidden_size=64, dropout=0.1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(8, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        return self.network(x)


class HousingPredictor(nn.Module):
    """Deployment/MLflow wrapper: raw inputs in, dollar estimates out."""
    def __init__(self, network, mean, scale):
        super().__init__()
        self.network = network
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, raw_features):
        x = (raw_features.float() - self.mean) / self.scale
        return self.network(x).clamp_min(0) * 100_000


def build_predictor(checkpoint):
    params = checkpoint["params"]
    network = HousePriceANN(params["hidden_size"], params["dropout"])
    network.load_state_dict(checkpoint["state_dict"])
    return HousingPredictor(network, checkpoint["mean"], checkpoint["scale"]).eval()


if __name__ == "__main__":
    model = HousePriceANN()
    print(model)
    print("Input: [32, 8] → Output:", model(torch.randn(32, 8)).shape)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
