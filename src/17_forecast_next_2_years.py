# src/17_forecast_next_2_years.py
import argparse
import importlib.util
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader

from common import FIG_DIR, LOOKBACK_MONTHS, RANDOM_SEED, ROOT, TAB_DIR
from dl_utils import FEATURE_COLS, FlatSequenceDataset, load_monthly_panel, masked_huber_loss, set_seed


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tcn_mod = load_module("tcn_mod", ROOT / "src" / "10_model_tcn.py")


class TCN24MonthForecaster(nn.Module):
    """সরাসরি পরের ২৪ মাস (২ বছর) পূর্বাভাসের জন্য TCN আর্কিটেকচার"""
    def __init__(self, in_features: int, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.encoder = tcn_mod.TCNEncoder(in_features, channels=(hidden_dim, hidden_dim, hidden_dim), dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 24),
        )

    def forward(self, x):
        return self.head(self.encoder(x))


def prepare_24m_arrays(df: pd.DataFrame, fit_end_year: int):
    units = df[["unit_id", "unit_name", "lat", "lon"]].drop_duplicates("unit_id").sort_values("unit_id").reset_index(drop=True)
    n_units = len(units)
    n_times = int(df["time_idx"].max()) + 1  # 324 (1998-01 .. 2024-12)

    scaler = RobustScaler()
    scaler.fit(df.loc[df["year"] <= fit_end_year, FEATURE_COLS].values)
    scaled = scaler.transform(df[FEATURE_COLS].values)

    feat_arr = np.zeros((n_times, n_units, len(FEATURE_COLS)), dtype=np.float32)
    pm25_arr = np.full((n_times, n_units), np.nan, dtype=np.float32)
    year_arr = np.zeros(n_times, dtype=np.int32)

    uid_to_idx = {u: i for i, u in enumerate(units["unit_id"])}
    feat_arr[df["time_idx"].values, df["unit_id"].map(uid_to_idx).values, :] = scaled.astype(np.float32)
    pm25_arr[df["time_idx"].values, df["unit_id"].map(uid_to_idx).values] = df["pm25"].values.astype(np.float32)
    for ti, yr in zip(df["time_idx"].values, df["year"].values):
        year_arr[ti] = int(yr)

    return units, feat_arr, pm25_arr, year_arr, n_times


def build_24m_sequences(feat_arr, pm25_arr, year_arr, n_times, train_end_yr: int, val_yr: int, test_yrs=None):
    L = LOOKBACK_MONTHS
    n_units = feat_arr.shape[1]
    max_t = n_times - 1
    X_l, Y_l, m_tr, m_va, m_te = [], [], [], [], []

    for t in range(L - 1, max_t):
        x_t = np.transpose(feat_arr[t - L + 1:t + 1], (1, 0, 2))
        iy = year_arr[t]
        y_t = np.zeros((n_units, 24), dtype=np.float32)
        mt = np.zeros((n_units, 24), dtype=np.float32)
        mv = np.zeros((n_units, 24), dtype=np.float32)
        ms = np.zeros((n_units, 24), dtype=np.float32)

        for hi, h in enumerate(range(1, 25)):
            if t + h <= max_t:
                ty = year_arr[t + h]
                vals = pm25_arr[t + h]
                ok = np.isfinite(vals)
                y_t[:, hi] = np.where(ok, vals, 0.0)
                if iy <= train_end_yr and ty <= train_end_yr:
                    mt[:, hi] = ok.astype(np.float32)
                elif ty == val_yr:
                    mv[:, hi] = ok.astype(np.float32)
                elif test_yrs and ty in test_yrs and iy <= min(test_yrs) - 1:
                    ms[:, hi] = ok.astype(np.float32)

        X_l.append(x_t); Y_l.append(y_t); m_tr.append(mt); m_va.append(mv); m_te.append(ms)

    return np.stack(X_l), np.stack(Y_l), np.stack(m_tr), np.stack(m_va), np.stack(m_te)


def train_tcn_24m(X, Y, M_tr, M_va, epochs=80, lr=1e-3, patience=12):
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T_seq, N, L, F = X.shape
    Xf, Yf = X.reshape(T_seq * N, L, F), Y.reshape(T_seq * N, 24)
    tr_ld = DataLoader(FlatSequenceDataset(Xf, Yf, M_tr.reshape(T_seq * N, 24)), batch_size=256, shuffle=True)
    va_ld = DataLoader(FlatSequenceDataset(Xf, Yf, M_va.reshape(T_seq * N, 24)), batch_size=256, shuffle=False)

    model = TCN24MonthForecaster(F).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)

    best_v, best_st, no_i = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        for xb, yb, mb in tr_ld:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            opt.zero_grad()
            loss = masked_huber_loss(model(xb), yb, mb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xb, yb, mb in va_ld:
                xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
                vl += masked_huber_loss(model(xb), yb, mb).item() * len(xb)
        vl /= max(1, len(va_ld.dataset))
        sched.step(vl)
        if vl < best_v:
            best_v, best_st, no_i = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            no_i += 1
            if no_i >= patience:
                break
    model.load_state_dict(best_st)
    model.eval()
    return model, device


def main(level: str):
    print("=" * 75)
    print(f"NEXT 2-YEAR (24-MONTH: 2025-2026) AIR POLLUTION FORECAST & INCREASE DETECTION ({level})")
    print("=" * 75)
    df = load_monthly_panel(level)

    # ধাপ ১: ২৪-মাসের ব্যাক-টেস্ট (Train: 1998-2021 | Val: 2022 | Test: 2023-2024)
    print("\n[Step 1/2] Running 24-month backtest on 2023-2024 to measure 2-year accuracy & uncertainty...")
    units, feat1, pm1, yr1, n_times = prepare_24m_arrays(df, fit_end_year=2021)
    X1, Y1, Mtr1, Mva1, Mte1 = build_24m_sequences(feat1, pm1, yr1, n_times, train_end_yr=2021, val_yr=2022, test_yrs={2023, 2024})
    m_bt, dev = train_tcn_24m(X1, Y1, Mtr1, Mva1)

    # ২০২২-১২ (time_idx=299 -> seq_idx = 299 - 11 = 288) থেকে পুরো ২৪ মাস (২০২৩-০১..২০২৪-১২) প্রেডিক্ট
    with torch.no_grad():
        x_2022_dec = torch.tensor(X1[288], dtype=torch.float32, device=dev)
        pred_bt_24m = m_bt(x_2022_dec).cpu().numpy()  # [N, 24]

    actual_bt_24m = pm1[300:324].T                     # [N, 24]
    err_bt = pred_bt_24m - actual_bt_24m
    mae_yr1 = float(np.mean(np.abs(err_bt[:, :12])))
    mae_yr2 = float(np.mean(np.abs(err_bt[:, 12:])))
    # ৯০% এবং ৯৫% কনফর্মাল রেসিডুয়াল ব্যান্ড
    q90_yr1 = float(np.quantile(np.abs(err_bt[:, :12]), 0.90))
    q90_yr2 = float(np.quantile(np.abs(err_bt[:, 12:]), 0.90))
    print(f"  -> Backtest 2023 (Months +1..+12)  MAE = {mae_yr1:.2f} ug/m3 | 90% Error Bound = +/-{q90_yr1:.2f}")
    print(f"  -> Backtest 2024 (Months +13..+24) MAE = {mae_yr2:.2f} ug/m3 | 90% Error Bound = +/-{q90_yr2:.2f}")

    # ধাপ ২: ১৯৯৮-২০২৪ সম্পূর্ণ ডেটায় মডেল ফিট করে ২০২৫ ও ২০২৬ (পরের ২৪ মাস) প্রেডিক্ট করা
    print("\n[Step 2/2] Fitting on 1998-2024 and forecasting NEXT 2 YEARS (Jan 2025 - Dec 2026)...")
    units, feat2, pm2, yr2, n_times = prepare_24m_arrays(df, fit_end_year=2023)
    X2, Y2, Mtr2, Mva2, _ = build_24m_sequences(feat2, pm2, yr2, n_times, train_end_yr=2023, val_yr=2024)
    m_final, dev = train_tcn_24m(X2, Y2, Mtr2, Mva2)

    # ইনপুট: ২০২৪ সালের ১২ মাস (time_idx 312..323 -> [N, 12, F])
    x_2024_dec = np.transpose(feat2[312:324], (1, 0, 2))
    with torch.no_grad():
        pred_next_24m = m_final(torch.tensor(x_2024_dec, dtype=torch.float32, device=dev)).cpu().numpy()  # [N, 24]

    # মাসিক ফোরকাস্ট টেবিল তৈরি (Jan 2025 - Dec 2026)
    future_dates = pd.date_range("2025-01-01", periods=24, freq="MS")
    monthly_rows = []
    for u_idx, u_row in units.iterrows():
        for m_i, dt in enumerate(future_dates):
            bound = q90_yr1 if m_i < 12 else q90_yr2
            val = float(pred_next_24m[u_idx, m_i])
            monthly_rows.append({
                "unit_id": u_row["unit_id"],
                "unit_name": u_row["unit_name"],
                "year": dt.year,
                "month": dt.month,
                "year_month": dt.strftime("%Y-%m"),
                "pred_pm25": round(val, 2),
                "ci90_low": round(max(0.0, val - bound), 2),
                "ci90_high": round(val + bound, 2),
            })
    df_monthly_fc = pd.DataFrame(monthly_rows)
    df_monthly_fc.to_csv(TAB_DIR / f"forecast_24months_2025_2026_{level}.csv", index=False)

    # জেলা/উপজেলা অনুযায়ী ২০২৪ বনাম ২০২৫ বনাম ২০২৬ বৃদ্ধির সামারি
    actual_2024_mean = pm2[312:324].mean(axis=0)
    pred_2025_mean = pred_next_24m[:, :12].mean(axis=1)
    pred_2026_mean = pred_next_24m[:, 12:].mean(axis=1)

    sum_df = pd.DataFrame({
        "unit_id": units["unit_id"],
        "unit_name": units["unit_name"],
        "actual_2024_mean": np.round(actual_2024_mean, 2),
        "forecast_2025_mean": np.round(pred_2025_mean, 2),
        "forecast_2026_mean": np.round(pred_2026_mean, 2),
        "expected_2yr_change_ugm3": np.round(pred_2026_mean - actual_2024_mean, 2),
        "expected_2yr_change_pct": np.round((pred_2026_mean - actual_2024_mean) / actual_2024_mean * 100.0, 2),
    }).sort_values("expected_2yr_change_ugm3", ascending=False)
    sum_df.to_csv(TAB_DIR / f"next_2years_increase_summary_{level}.csv", index=False)

    print(f"\n=== NATIONAL 2-YEAR PROJECTION ({level.upper()}) ===")
    print(f"  - Actual 2024 National Mean    : {actual_2024_mean.mean():.2f} ug/m3")
    print(f"  - Forecast 2025 National Mean  : {pred_2025_mean.mean():.2f} ug/m3 (vs 2024: {pred_2025_mean.mean() - actual_2024_mean.mean():+.2f})")
    print(f"  - Forecast 2026 National Mean  : {pred_2026_mean.mean():.2f} ug/m3 (vs 2024: {pred_2026_mean.mean() - actual_2024_mean.mean():+.2f})")
    print(f"  - Units Projected to INCREASE  : {(sum_df['expected_2yr_change_ugm3'] > 0).sum()} / {len(sum_df)}")
    print("\n  --- Top 8 Units with Highest Projected 2-Year Increase (2024 -> 2026) ---")
    print(sum_df.head(8)[["unit_name", "actual_2024_mean", "forecast_2025_mean", "forecast_2026_mean", "expected_2yr_change_ugm3", "expected_2yr_change_pct"]].to_string(index=False))

    # ভিজ্যুয়ালাইজেশন: ২০১৮-২০২৪ আসল + ২০২৫-২০২৬ ফোরকাস্ট (৯০% ব্যান্ডসহ)
    nat_hist = df[df["year"] >= 2018].groupby(["year", "month"], as_index=False)["pm25"].mean()
    nat_hist["dt"] = pd.to_datetime(nat_hist[["year", "month"]].assign(day=1))
    nat_fc = df_monthly_fc.groupby("year_month", as_index=False)[["pred_pm25", "ci90_low", "ci90_high"]].mean()
    nat_fc["dt"] = pd.to_datetime(nat_fc["year_month"] + "-01")

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(nat_hist["dt"], nat_hist["pm25"], color="#1f4e79", linewidth=2, label="Observed SatPM2.5 (2018-2024)")
    ax.plot(nat_fc["dt"], nat_fc["pred_pm25"], color="#d62728", linewidth=2.2, linestyle="--", label="TCN 24-Month Forecast (2025-2026)")
    ax.fill_between(nat_fc["dt"], nat_fc["ci90_low"], nat_fc["ci90_high"], color="#d62728", alpha=0.18, label="90% Conformal Uncertainty Band")
    ax.axvline(pd.Timestamp("2024-12-15"), color="black", linestyle=":", linewidth=1.2)
    ax.set_title(f"Bangladesh National PM2.5: Historical (2018-2024) & Next 2-Year Forecast (2025-2026) [{level}]")
    ax.set_ylabel("PM2.5 (ug/m3)")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"next_2years_forecast_2025_2026_{level}.png", dpi=200)
    plt.close(fig)
    print(f"\n[DONE] Saved 2-year forecast CSV & plot to {TAB_DIR} and {FIG_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["districts", "upazilas"], default="districts")
    args = parser.parse_args()
    main(args.level)