import argparse
import importlib.util
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing

from dl_utils import (
    FEATURE_COLS, build_panel_tensors, build_haversine_knn_graph,
    masked_huber_loss, evaluate_and_save_predictions, set_seed
)
from common import HORIZONS_MONTHS, MODEL_DIR, ROOT

# 10_model_tcn.py থেকে TCNEncoder লোড করা
_spec = importlib.util.spec_from_file_location("tcn_mod", ROOT / "src" / "10_model_tcn.py")
_tcn_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tcn_mod)
TCNEncoder = _tcn_mod.TCNEncoder


class WeightedSAGEConv(MessagePassing):
    """রোডম্যাপ অনুযায়ী Gaussian distance-weighted Inductive GraphSAGE লেয়ার"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(aggr="add")
        self.lin_self = nn.Linear(in_channels, out_channels)
        self.lin_neigh = nn.Linear(in_channels, out_channels)

    def forward(self, x, edge_index, edge_weight):
        _, col = edge_index
        deg = torch.zeros(x.size(0), device=x.device).scatter_add_(0, col, edge_weight)
        norm_w = edge_weight / (deg[col] + 1e-8)
        out_neigh = self.propagate(edge_index, x=x, norm_w=norm_w)
        return self.lin_self(x) + self.lin_neigh(out_neigh)

    def message(self, x_j, norm_w):
        return x_j * norm_w.view(-1, 1)


class InductiveGraphSAGETCN(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.tcn = TCNEncoder(in_features, channels=(hidden_dim, hidden_dim, hidden_dim), dropout=dropout)
        self.sage1 = WeightedSAGEConv(hidden_dim, hidden_dim)
        self.sage2 = WeightedSAGEConv(hidden_dim, hidden_dim)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

        # Concatenation (TCN + GraphSAGE + Static lat/lon [শেষ ২টি ফিচার]) + MLP Head
        self.fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, len(HORIZONS_MONTHS)),
        )

    def forward(self, x_nodes, edge_index, edge_weight):
        # x_nodes: [N_nodes, L=12, F=11]
        h_temp = self.tcn(x_nodes)                                  # [N, hidden_dim]
        h_spat = self.drop(self.act(self.sage1(h_temp, edge_index, edge_weight)))
        h_spat = self.drop(self.act(self.sage2(h_spat, edge_index, edge_weight)))
        static_geo = x_nodes[:, -1, -2:]                            # scaled lat, lon
        fused = torch.cat([h_temp, h_spat, static_geo], dim=-1)
        return self.fusion_mlp(fused)


def main(level: str, k_neighbors: int = 5, epochs: int = 100, lr: float = 1e-3, patience: int = 15):
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_panel_tensors(level)
    edge_index, edge_weight, sigma_km = build_haversine_knn_graph(bundle["units"], k=k_neighbors)
    edge_index, edge_weight = edge_index.to(device), edge_weight.to(device)

    X = torch.tensor(bundle["X"], dtype=torch.float32, device=device)               # [T_seq, N, L, F]
    Y = torch.tensor(bundle["Y"], dtype=torch.float32, device=device)               # [T_seq, N, 4]
    M_tr = torch.tensor(bundle["mask_train"], dtype=torch.float32, device=device)
    M_va = torch.tensor(bundle["mask_val"], dtype=torch.float32, device=device)

    train_t_idx = torch.where(M_tr.sum(dim=(1, 2)) > 0)[0].cpu().numpy()
    val_t_idx = torch.where(M_va.sum(dim=(1, 2)) > 0)[0].cpu().numpy()

    model = InductiveGraphSAGETCN(in_features=len(FEATURE_COLS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    best_val = float("inf")
    best_path = MODEL_DIR / f"graphsage_tcn_{level}_best.pt"
    no_imp = 0

    print(f"Training Inductive GraphSAGE-TCN ({level}, k={k_neighbors}, sigma={sigma_km:.1f} km) on {device}...")
    for ep in range(1, epochs + 1):
        model.train()
        np.random.shuffle(train_t_idx)
        for t in train_t_idx:
            optimizer.zero_grad()
            pred = model(X[t], edge_index, edge_weight)
            loss = masked_huber_loss(pred, Y[t], M_tr[t])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for t in val_t_idx:
                pred = model(X[t], edge_index, edge_weight)
                val_losses.append(masked_huber_loss(pred, Y[t], M_va[t]).item())
        va_loss = float(np.mean(val_losses))
        scheduler.step(va_loss)

        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), best_path)
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                print(f"  Early stopping at epoch {ep} (best val loss={best_val:.4f})")
                break

    model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()
    preds = []
    with torch.no_grad():
        for t in range(len(X)):
            preds.append(model(X[t], edge_index, edge_weight).cpu().numpy())
    pred_all = np.stack(preds, axis=0)
    evaluate_and_save_predictions("GraphSAGE_TCN", level, bundle, pred_all)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["districts", "upazilas"], default="districts")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    main(args.level, k_neighbors=args.k)