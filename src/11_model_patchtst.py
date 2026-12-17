import argparse
import torch
import torch.nn as nn
from dl_utils import FEATURE_COLS, train_flat_torch_model
from common import LOOKBACK_MONTHS, HORIZONS_MONTHS


class PatchTSTForecaster(nn.Module):
    """Channel-independent PatchTST: ১২ মাসের লুকব্যাককে ৩-মাসের (১ ঋতু) ৪টি প্যাচে ভাগ করে"""
    def __init__(self, in_features: int, seq_len: int = LOOKBACK_MONTHS,
                 patch_len: int = 3, stride: int = 3, d_model: int = 32,
                 nhead: int = 4, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.in_features = in_features
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = (seq_len - patch_len) // stride + 1

        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_features * self.n_patches * d_model, 64),
            nn.ReLU(),
            nn.Linear(64, len(HORIZONS_MONTHS)),
        )

    def forward(self, x):
        # x: [B, L, F] -> [B*F, n_patches, patch_len]
        b, l, f = x.shape
        x_ch = x.transpose(1, 2).reshape(b * f, l)
        patches = x_ch.unfold(dimension=1, size=self.patch_len, step=self.stride)
        z = self.patch_proj(patches) + self.pos_emb
        z = self.encoder(z)                      # [B*F, n_patches, d_model]
        z = z.reshape(b, f, self.n_patches, -1)  # [B, F, n_patches, d_model]
        return self.head(z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["districts", "upazilas"], default="districts")
    args = parser.parse_args()
    model = PatchTSTForecaster(in_features=len(FEATURE_COLS))
    train_flat_torch_model(model, "PatchTST", args.level)