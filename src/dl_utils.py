# src/dl_utils.py
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler
from torch.utils.data import Dataset, DataLoader

from common import (
    PROCESSED_DIR, TAB_DIR, MODEL_DIR,
    TRAIN_END_YEAR, VAL_YEAR, TEST_YEAR,
    LOOKBACK_MONTHS, HORIZONS_MONTHS, RANDOM_SEED, compute_metrics
)

FEATURE_COLS = [
    "pm25",
    "temp_mean_C", "rh_mean_pct", "precip_total_mm",
    "wind_speed_ms", "solar_rad_MJm2", "pressure_msl_hPa",
    "month_sin", "month_cos", "lat", "lon"
]


def set_seed(seed: int = RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_monthly_panel(level: str = "districts") -> pd.DataFrame:
    fname = "satpm_districts_monthly_1998_2024.csv" if level == "districts" else "satpm_upazilas_monthly_1998_2024.csv"
    df = pd.read_csv(PROCESSED_DIR / fname)
    df = df.sort_values(["unit_id", "year", "month"]).reset_index(drop=True)
    df["time_idx"] = (df["year"] - 1998) * 12 + (df["month"] - 1)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)

    w_cols = ["temp_mean_C", "rh_mean_pct", "precip_total_mm", "wind_speed_ms", "solar_rad_MJm2", "pressure_msl_hPa"]
    df[w_cols] = df.groupby("unit_id")[w_cols].ffill().bfill()
    return df


def build_panel_tensors(level: str = "districts"):
    df = load_monthly_panel(level)
    units = df[["unit_id", "unit_name", "lat", "lon"]].drop_duplicates("unit_id").sort_values("unit_id").reset_index(drop=True)
    n_units = len(units)
    n_times = int(df["time_idx"].max()) + 1

    # কেবল Train পিরিয়ডে (<= 2022) Scaler ফিট করা (Zero Data Leakage)
    train_mask_rows = df["year"] <= TRAIN_END_YEAR
    scaler = RobustScaler()
    scaler.fit(df.loc[train_mask_rows, FEATURE_COLS].values)
    scaled_feats = scaler.transform(df[FEATURE_COLS].values)

    feat_arr = np.zeros((n_times, n_units, len(FEATURE_COLS)), dtype=np.float32)
    pm25_arr = np.full((n_times, n_units), np.nan, dtype=np.float32)
    year_arr = np.zeros(n_times, dtype=np.int32)

    uid_to_idx = {uid: i for i, uid in enumerate(units["unit_id"])}
    u_indices = df["unit_id"].map(uid_to_idx).values
    t_indices = df["time_idx"].values

    feat_arr[t_indices, u_indices, :] = scaled_feats.astype(np.float32)
    pm25_arr[t_indices, u_indices] = df["pm25"].values.astype(np.float32)
    for t_i, yr in zip(t_indices, df["year"].values):
        year_arr[t_i] = int(yr)

    L = LOOKBACK_MONTHS
    H = HORIZONS_MONTHS
    max_t = n_times - 1

    X_list, Y_list, P_list = [], [], []
    m_train, m_val, m_test = [], [], []

    for t in range(L - 1, max_t):
        x_t = np.transpose(feat_arr[t - L + 1: t + 1, :, :], (1, 0, 2))
        pers_t = pm25_arr[t, :]
        issue_yr = year_arr[t]

        y_t = np.zeros((n_units, len(H)), dtype=np.float32)
        tr_m = np.zeros((n_units, len(H)), dtype=np.float32)
        va_m = np.zeros((n_units, len(H)), dtype=np.float32)
        te_m = np.zeros((n_units, len(H)), dtype=np.float32)

        for hi, h in enumerate(H):
            if t + h <= max_t:
                target_yr = year_arr[t + h]
                vals = pm25_arr[t + h, :]
                valid = np.isfinite(vals) & np.isfinite(pers_t)
                y_t[:, hi] = np.where(valid, vals, 0.0)
                if issue_yr <= TRAIN_END_YEAR and target_yr <= TRAIN_END_YEAR:
                    tr_m[:, hi] = valid.astype(np.float32)
                elif target_yr == VAL_YEAR:
                    va_m[:, hi] = valid.astype(np.float32)
                elif target_yr == TEST_YEAR:
                    te_m[:, hi] = valid.astype(np.float32)

        X_list.append(x_t)
        Y_list.append(y_t)
        P_list.append(pers_t)
        m_train.append(tr_m)
        m_val.append(va_m)
        m_test.append(te_m)

    train_pm = pm25_arr[year_arr <= TRAIN_END_YEAR, :]
    naive_train_mae = float(np.nanmean(np.abs(train_pm[1:] - train_pm[:-1])))

    return {
        "units": units,
        "X": np.stack(X_list, axis=0),
        "Y": np.stack(Y_list, axis=0),
        "P": np.stack(P_list, axis=0),
        "mask_train": np.stack(m_train, axis=0),
        "mask_val": np.stack(m_val, axis=0),
        "mask_test": np.stack(m_test, axis=0),
        "naive_train_mae": naive_train_mae,
        "scaler": scaler,
    }


def build_haversine_knn_graph(units_df: pd.DataFrame, k: int = 5):
    lat_rad = np.radians(units_df["lat"].values)
    lon_rad = np.radians(units_df["lon"].values)
    n = len(units_df)

    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon / 2.0) ** 2
    dist_km = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    src_list, dst_list, knn_dists = [], [], []
    for dst in range(n):
        order = np.argsort(dist_km[:, dst])
        nbrs = [i for i in order if i != dst][:k]
        for src in nbrs:
            src_list.append(src)
            dst_list.append(dst)
            knn_dists.append(dist_km[src, dst])

    knn_dists = np.array(knn_dists, dtype=np.float32)
    sigma = float(np.median(knn_dists)) if len(knn_dists) > 0 else 1.0
    weights = np.exp(-(knn_dists ** 2) / (2.0 * (sigma ** 2) + 1e-8)).astype(np.float32)

    edge_index = torch.tensor(np.array([src_list, dst_list]), dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float32)
    return edge_index, edge_weight, sigma


class FlatSequenceDataset(Dataset):
    def __init__(self, X, Y, M):
        active = M.sum(axis=-1) > 0
        self.X = torch.tensor(X[active], dtype=torch.float32)
        self.Y = torch.tensor(Y[active], dtype=torch.float32)
        self.M = torch.tensor(M[active], dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx], self.M[idx]


def masked_huber_loss(pred, target, mask):
    loss_fn = nn.SmoothL1Loss(reduction="none", beta=5.0)
    raw_loss = loss_fn(pred, target) * mask
    return raw_loss.sum() / (mask.sum() + 1e-8)


def evaluate_and_save_predictions(model_name: str, level: str, bundle: dict, pred_all: np.ndarray):
    Y = bundle["Y"]
    P = bundle["P"]
    naive_mae = bundle["naive_train_mae"]
    rows = []

    for split_name, mask_key in [("val_2023", "mask_val"), ("test_2024", "mask_test")]:
        M = bundle[mask_key]
        for hi, h in enumerate(HORIZONS_MONTHS):
            m_h = M[:, :, hi] > 0
            y_true = Y[:, :, hi][m_h]
            y_pred = pred_all[:, :, hi][m_h]
            y_pers = P[m_h]
            met = compute_metrics(y_true, y_pred, y_pers=y_pers, y_naive_train_mae=naive_mae)
            met.update({"model": model_name, "level": level, "split": split_name, "horizon_months": h})
            rows.append(met)

    df_res = pd.DataFrame(rows)
    out_csv = TAB_DIR / f"metrics_{model_name.lower()}_{level}.csv"
    df_res.to_csv(out_csv, index=False)

    print(f"\n=== {model_name} ({level}) TEST (2024) RESULTS ===")
    print(df_res[df_res["split"] == "test_2024"][["horizon_months", "n", "MAE", "RMSE", "R2", "MBE", "Skill_vs_Pers"]].to_string(index=False))
    print(f"Saved metrics -> {out_csv}")
    return df_res


def train_flat_torch_model(model: nn.Module, model_name: str, level: str,
                           epochs: int = 80, batch_size: int = 256, lr: float = 1e-3, patience: int = 12):
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_panel_tensors(level)

    X, Y = bundle["X"], bundle["Y"]
    T_seq, N, L, F = X.shape

    X_flat = X.reshape(T_seq * N, L, F)
    Y_flat = Y.reshape(T_seq * N, len(HORIZONS_MONTHS))
    M_tr = bundle["mask_train"].reshape(T_seq * N, len(HORIZONS_MONTHS))
    M_va = bundle["mask_val"].reshape(T_seq * N, len(HORIZONS_MONTHS))

    tr_loader = DataLoader(FlatSequenceDataset(X_flat, Y_flat, M_tr), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(FlatSequenceDataset(X_flat, Y_flat, M_va), batch_size=batch_size, shuffle=False)

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    best_val = float("inf")
    best_path = MODEL_DIR / f"{model_name.lower()}_{level}_best.pt"
    no_imp = 0

    print(f"Training {model_name} on {device} | Train samples={len(tr_loader.dataset):,}, Val samples={len(va_loader.dataset):,}")
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb, mb in tr_loader:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            optimizer.zero_grad()
            loss = masked_huber_loss(model(xb), yb, mb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, yb, mb in va_loader:
                xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
                va_loss += masked_huber_loss(model(xb), yb, mb).item() * len(xb)
        va_loss /= max(1, len(va_loader.dataset))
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

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_flat), 512):
            xb = torch.tensor(X_flat[i:i + 512], dtype=torch.float32, device=device)
            preds.append(model(xb).cpu().numpy())
    pred_all = np.concatenate(preds, axis=0).reshape(T_seq, N, len(HORIZONS_MONTHS))
    return evaluate_and_save_predictions(model_name, level, bundle, pred_all)
