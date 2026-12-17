import argparse
import torch.nn as nn
from dl_utils import FEATURE_COLS, train_flat_torch_model
from common import HORIZONS_MONTHS


class LSTMForecaster(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(in_features, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, len(HORIZONS_MONTHS)),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["districts", "upazilas"], default="districts")
    args = parser.parse_args()
    model = LSTMForecaster(in_features=len(FEATURE_COLS))
    train_flat_torch_model(model, "LSTM", args.level)