# src/13_generalization_ablation.py
import sys
import argparse
import importlib.util
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader
from catboost import CatBoostRegressor

from common import (
    TAB_DIR, TRAIN_END_YEAR, VAL_YEAR, TEST_YEAR,
    LOOKBACK_MONTHS, HORIZONS_MONTHS, RANDOM_SEED, ROOT, compute_metrics
)
from dl_utils import (
    FEATURE_COLS, load_monthly_panel, build_panel_tensors,
    build_haversine_knn_graph, FlatSequenceDataset, masked_huber_loss, set_seed
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cat_mod = load_module("cat_mod", ROOT / "src" / "7_model_catboost.py")
lstm_mod = load_module("lstm_mod", ROOT / "src" / "8_model_lstm.py")
tcn_mod = load_module("tcn_mod", ROOT / "src" / "10_model_tcn.py")
sage_mod = load_module("sage_mod", ROOT / "src" / "12_model_graphsage_tcn.py")


def split_units_stratified(units_df: pd.DataFrame, df_full: pd.DataFrame):
    """অক্ষাংশ (latitude) অনুযায়ী স্ট্র্যাটিফাইড ৭০% ট্রেন, ১৫% ভ্যালিডেশন, ১৫% সম্পূর্ণ অদেখা টেস্ট ইউনিট"""
    u_sorted = units_df.sort_values("lat").reset_index(drop=True)
    n = len(u_sorted)
    rng = np.random.default_rng(RANDOM_SEED)

    train_idx, val_idx, test_idx = [], [], []
    # প্রতি ৫টি অক্ষাংশ-ব্যান্ডে ভাগ করে স্ট্র্যাটিফাইড স্যাম্পলিং
    for band in np.array_split(np.arange(n), max(1, n // 7)):
        perm = rng.permutation(band)
        n_te = max(1, int(round(len(perm) * 0.15)))
        n_va = max(1, int(round(len(perm) * 0.15)))
        test_idx.extend(perm[:n_te])
        val_idx.extend(perm[n_te:n_te + n_va])
        train_idx.extend(perm[n_te + n_va:])

    return (
        set(u_sorted.loc[train_idx, "unit_id"]),
        set(u_sorted.loc[val_idx, "unit_id"]),
        set(u_sorted.loc[test_idx, "unit_id"]),
    )


def run_unseen_transfer_experiment(level: str):
    """Experiment B & D: অদেখা (Held-out) জেলা/উপজেলা + ভবিষ্যৎ ২০২৪ টেস্ট"""
    print("\n" + "=" * 75)
    print(f"EXPERIMENT B/D: CROSS-UNIT ZERO-SHOT TRANSFER + 2024 TEST ({level})")
    print("=" * 75)
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_monthly_panel(level)
    units = df[["unit_id", "unit_name", "lat", "lon"]].drop_duplicates("unit_id").sort_values("unit_id").reset_index(drop=True)
    tr_uids, va_uids, te_uids = split_units_stratified(units, df)
    print(f"Unit Split -> Train: {len(tr_uids)} | Val (unseen): {len(va_uids)} | Test (unseen): {len(te_uids)}")

    # স্কেলার কেবল Train ইউনিট ও Train বছর (<=2022) থেকে ফিট হবে (শতভাগ Leakage-মুক্ত)
    fit_rows = df["unit_id"].isin(tr_uids) & (df["year"] <= TRAIN_END_YEAR)
    scaler = RobustScaler()
    scaler.fit(df.loc[fit_rows, FEATURE_COLS].values)
    scaled = scaler.transform(df[FEATURE_COLS].values)

    n_units = len(units)
    n_times = int(df["time_idx"].max()) + 1
    uid_to_idx = {u: i for i, u in enumerate(units["unit_id"])}

    feat_arr = np.zeros((n_times, n_units, len(FEATURE_COLS)), dtype=np.float32)
    pm25_arr = np.full((n_times, n_units), np.nan, dtype=np.float32)
    year_arr = np.zeros(n_times, dtype=np.int32)

    feat_arr[df["time_idx"].values, df["unit_id"].map(uid_to_idx).values, :] = scaled.astype(np.float32)
    pm25_arr[df["time_idx"].values, df["unit_id"].map(uid_to_idx).values] = df["pm25"].values.astype(np.float32)
    for ti, yr in zip(df["time_idx"].values, df["year"].values):
        year_arr[ti] = int(yr)

    tr_u_mask = np.array([u in tr_uids for u in units["unit_id"]])
    va_u_mask = np.array([u in va_uids for u in units["unit_id"]])
    te_u_mask = np.array([u in te_uids for u in units["unit_id"]])

    L, H, max_t = LOOKBACK_MONTHS, HORIZONS_MONTHS, n_times - 1
    X_l, Y_l, P_l, m_tr_l, m_va_l, m_te_l = [], [], [], [], [], []
    for t in range(L - 1, max_t):
        x_t = np.transpose(feat_arr[t - L + 1:t + 1], (1, 0, 2))
        pers_t = pm25_arr[t]
        iy = year_arr[t]
        y_t = np.zeros((n_units, 4), dtype=np.float32)
        mt, mv, ms = np.zeros((n_units, 4), dtype=np.float32), np.zeros((n_units, 4), dtype=np.float32), np.zeros((n_units, 4), dtype=np.float32)
        for hi, h in enumerate(H):
            if t + h <= max_t:
                ty = year_arr[t + h]
                vals = pm25_arr[t + h]
                ok = np.isfinite(vals) & np.isfinite(pers_t)
                y_t[:, hi] = np.where(ok, vals, 0.0)
                if iy <= TRAIN_END_YEAR and ty <= TRAIN_END_YEAR:
                    mt[:, hi] = (ok & tr_u_mask).astype(np.float32)
                elif ty == VAL_YEAR:
                    mv[:, hi] = (ok & va_u_mask).astype(np.float32)
                elif ty == TEST_YEAR:
                    ms[:, hi] = (ok & te_u_mask).astype(np.float32)
        X_l.append(x_t); Y_l.append(y_t); P_l.append(pers_t)
        m_tr_l.append(mt); m_va_l.append(mv); m_te_l.append(ms)

    X = np.stack(X_l); Y = np.stack(Y_l); P = np.stack(P_l)
    M_tr, M_va, M_te = np.stack(m_tr_l), np.stack(m_va_l), np.stack(m_te_l)
    T_seq, N, _, F = X.shape
    naive_mae = float(np.nanmean(np.abs(pm25_arr[1:300, tr_u_mask] - pm25_arr[:299, tr_u_mask])))

    results = []
    def record(mname, pred_all):
        for hi, h in enumerate(H):
            m = M_te[:, :, hi] > 0
            met = compute_metrics(Y[:, :, hi][m], pred_all[:, :, hi][m], P[m], naive_mae)
            met.update({"experiment": "Exp_BD_Unseen2024", "model": mname, "horizon": h})
            results.append(met)

    # ১) SeasonalNaive12 (Unseen 2024)
    pred_sn = np.zeros_like(Y)
    for si, t in enumerate(range(L - 1, max_t)):
        for hi, h in enumerate(H):
            if t + h - 12 >= 0:
                pred_sn[si, :, hi] = pm25_arr[t + h - 12]
    record("SeasonalNaive12", pred_sn)

    # ২) CatBoost (Unseen 2024)
    Xf = cat_mod.extract_tabular_features(X.reshape(T_seq * N, L, F))
    Yf = Y.reshape(T_seq * N, 4)
    mtr_f, mva_f = M_tr.reshape(T_seq * N, 4), M_va.reshape(T_seq * N, 4)
    pred_cb = np.zeros_like(Yf)
    for hi in range(4):
        cb = CatBoostRegressor(iterations=800, learning_rate=0.05, depth=6, random_seed=RANDOM_SEED, verbose=False)
        cb.fit(Xf[mtr_f[:, hi] > 0], Yf[mtr_f[:, hi] > 0, hi],
               eval_set=(Xf[mva_f[:, hi] > 0], Yf[mva_f[:, hi] > 0, hi]), early_stopping_rounds=50)
        pred_cb[:, hi] = cb.predict(Xf)
    record("CatBoost", pred_cb.reshape(T_seq, N, 4))

    # ৩) LSTM & TCN (Unseen 2024)
    for mname, net in [("LSTM", lstm_mod.LSTMForecaster(F)), ("TCN", tcn_mod.TCNForecaster(F))]:
        set_seed()
        net = net.to(device)
        tr_ld = DataLoader(FlatSequenceDataset(X.reshape(T_seq * N, L, F), Yf, mtr_f), batch_size=256, shuffle=True)
        va_ld = DataLoader(FlatSequenceDataset(X.reshape(T_seq * N, L, F), Yf, mva_f), batch_size=256, shuffle=False)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        best_v, best_st, no_i = float("inf"), None, 0
        for _ in range(70):
            net.train()
            for xb, yb, mb in tr_ld:
                xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
                opt.zero_grad()
                loss = masked_huber_loss(net(xb), yb, mb)
                loss.backward()
                opt.step()
            net.eval()
            vl = sum(masked_huber_loss(net(xb.to(device)), yb.to(device), mb.to(device)).item() * len(xb) for xb, yb, mb in va_ld) / max(1, len(va_ld.dataset))
            if vl < best_v:
                best_v, best_st, no_i = vl, {k: v.cpu().clone() for k, v in net.state_dict().items()}, 0
            else:
                no_i += 1
                if no_i >= 10:
                    break
        net.load_state_dict(best_st)
        net.eval()
        with torch.no_grad():
            p_flat = net(torch.tensor(X.reshape(T_seq * N, L, F), dtype=torch.float32, device=device)).cpu().numpy()
        record(mname, p_flat.reshape(T_seq, N, 4))

    # ৪) Inductive GraphSAGE-TCN (Train গ্রাফ কেবল Train ইউনিটের ভেতর, Test গ্রাফ Inductive)
    set_seed()
    tr_indices = np.where(tr_u_mask)[0]
    tr_units_df = units.iloc[tr_indices].reset_index(drop=True)
    ei_tr, ew_tr, _ = build_haversine_knn_graph(tr_units_df, k=5)
    ei_full, ew_full, _ = build_haversine_knn_graph(units, k=5)
    ei_tr, ew_tr = ei_tr.to(device), ew_tr.to(device)
    ei_full, ew_full = ei_full.to(device), ew_full.to(device)

    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    Y_t = torch.tensor(Y, dtype=torch.float32, device=device)
    M_tr_t = torch.tensor(M_tr, dtype=torch.float32, device=device)
    M_va_t = torch.tensor(M_va, dtype=torch.float32, device=device)

    gmodel = sage_mod.InductiveGraphSAGETCN(F).to(device)
    opt = torch.optim.AdamW(gmodel.parameters(), lr=1e-3, weight_decay=1e-4)
    tr_ts = torch.where(M_tr_t.sum(dim=(1, 2)) > 0)[0].cpu().numpy()
    va_ts = torch.where(M_va_t.sum(dim=(1, 2)) > 0)[0].cpu().numpy()

    best_v, best_st, no_i = float("inf"), None, 0
    for _ in range(80):
        gmodel.train()
        np.random.shuffle(tr_ts)
        for t in tr_ts:
            opt.zero_grad()
            # ট্রেনিংয়ের সময় কেবল Train নোড ও তাদের নিজস্ব গ্রাফ ব্যবহার করা হচ্ছে!
            pred = gmodel(X_t[t, tr_indices], ei_tr, ew_tr)
            loss = masked_huber_loss(pred, Y_t[t, tr_indices], M_tr_t[t, tr_indices])
            loss.backward()
            nn.utils.clip_grad_norm_(gmodel.parameters(), 1.0)
            opt.step()
        gmodel.eval()
        with torch.no_grad():
            vl = float(np.mean([masked_huber_loss(gmodel(X_t[t], ei_full, ew_full), Y_t[t], M_va_t[t]).item() for t in va_ts]))
        if vl < best_v:
            best_v, best_st, no_i = vl, {k: v.cpu().clone() for k, v in gmodel.state_dict().items()}, 0
        else:
            no_i += 1
            if no_i >= 12:
                break
    gmodel.load_state_dict(best_st)
    gmodel.eval()
    with torch.no_grad():
        pred_sage = np.stack([gmodel(X_t[t], ei_full, ew_full).cpu().numpy() for t in range(T_seq)], axis=0)
    record("GraphSAGE_TCN", pred_sage)

    df_exp = pd.DataFrame(results)
    out_csv = TAB_DIR / f"exp_bd_unseen_transfer_{level}.csv"
    df_exp.to_csv(out_csv, index=False)
    print("\n--- Unseen-Unit + Future-2024 Stress Test Summary (MAE) ---")
    print(df_exp.pivot(index="model", columns="horizon", values="MAE").round(4).to_string())
    print(f"Saved -> {out_csv}")


def run_ablation_study(level: str):
    """Ablations A0 (Full), A1 (TCN-only), A2 (No Weather), A5 (k=3, 5, 8)"""
    print("\n" + "=" * 75)
    print(f"ABLATION STUDY (A0, A2 No-Weather, A5 k=3/5/8) ({level})")
    print("=" * 75)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_panel_tensors(level)

    configs = [
        ("A0_Full_k5", False, 5),
        ("A2_NoWeather_k5", True, 5),
        ("A5_Graph_k3", False, 3),
        ("A5_Graph_k8", False, 8),
    ]
    rows = []
    for cfg_name, drop_w, k_val in configs:
        set_seed()
        X_np = bundle["X"].copy()
        if drop_w:
            # ১ থেকে ৬ নম্বর কলাম (আবহাওয়া) বাদ দিয়ে কেবল PM2.5 + Time + Geo রাখা
            keep_idx = [0, 7, 8, 9, 10]
            X_np = X_np[:, :, :, keep_idx]

        F_dim = X_np.shape[-1]
        ei, ew, _ = build_haversine_knn_graph(bundle["units"], k=k_val)
        ei, ew = ei.to(device), ew.to(device)
        X_t = torch.tensor(X_np, dtype=torch.float32, device=device)
        Y_t = torch.tensor(bundle["Y"], dtype=torch.float32, device=device)
        M_tr = torch.tensor(bundle["mask_train"], dtype=torch.float32, device=device)
        M_va = torch.tensor(bundle["mask_val"], dtype=torch.float32, device=device)

        tr_ts = torch.where(M_tr.sum(dim=(1, 2)) > 0)[0].cpu().numpy()
        va_ts = torch.where(M_va.sum(dim=(1, 2)) > 0)[0].cpu().numpy()

        model = sage_mod.InductiveGraphSAGETCN(F_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best_v, best_st, no_i = float("inf"), None, 0
        for _ in range(80):
            model.train()
            np.random.shuffle(tr_ts)
            for t in tr_ts:
                opt.zero_grad()
                loss = masked_huber_loss(model(X_t[t], ei, ew), Y_t[t], M_tr[t])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                vl = float(np.mean([masked_huber_loss(model(X_t[t], ei, ew), Y_t[t], M_va[t]).item() for t in va_ts]))
            if vl < best_v:
                best_v, best_st, no_i = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
            else:
                no_i += 1
                if no_i >= 12:
                    break
        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            pred = np.stack([model(X_t[t], ei, ew).cpu().numpy() for t in range(len(X_t))], axis=0)

        M_te = bundle["mask_test"]
        for hi, h in enumerate(HORIZONS_MONTHS):
            m = M_te[:, :, hi] > 0
            met = compute_metrics(bundle["Y"][:, :, hi][m], pred[:, :, hi][m], bundle["P"][m], bundle["naive_train_mae"])
            met.update({"config": cfg_name, "horizon": h, "best_val_loss": round(best_v, 4)})
            rows.append(met)
        print(f"  -> Finished {cfg_name} (best_val={best_v:.4f})")

    df_ab = pd.DataFrame(rows)
    out_csv = TAB_DIR / f"ablation_results_{level}.csv"
    df_ab.to_csv(out_csv, index=False)
    print("\n--- Ablation Test (2024) MAE Summary ---")
    print(df_ab.pivot(index="config", columns="horizon", values="MAE").round(4).to_string())
    print(f"Saved -> {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["districts", "upazilas"], default="districts")
    args = parser.parse_args()
    run_unseen_transfer_experiment(args.level)
    run_ablation_study(args.level)