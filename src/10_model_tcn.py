import argparse
import torch.nn as nn
from dl_utils import FEATURE_COLS, train_flat_torch_model
from common import HORIZONS_MONTHS


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous() if self.chomp_size > 0 else x


class TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.net(x) + self.downsample(x))


class TCNEncoder(nn.Module):
    def __init__(self, in_features: int, channels=(64, 64, 64), kernel_size: int = 3, dropout: float = 0.2):
        super().__init__()
        layers = []
        for i, out_ch in enumerate(channels):
            in_ch = in_features if i == 0 else channels[i - 1]
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size=kernel_size, dilation=2 ** i, dropout=dropout))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # x: [B, L, F] -> [B, F, L]
        out = self.network(x.transpose(1, 2))
        return out[:, :, -1]


class TCNForecaster(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.encoder = TCNEncoder(in_features, channels=(hidden_dim, hidden_dim, hidden_dim), dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, len(HORIZONS_MONTHS)),
        )

    def forward(self, x):
        return self.head(self.encoder(x))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["districts", "upazilas"], default="districts")
    args = parser.parse_args()
    model = TCNForecaster(in_features=len(FEATURE_COLS))
    train_flat_torch_model(model, "TCN", args.level)