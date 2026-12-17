# src/14_statistical_tests.py
import sys
import argparse
import importlib.util
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from scipy.stats import t as t_dist
from statsmodels.stats.multitest import multipletests

from common import (
    TAB_DIR, FIG_DIR, MODEL_DIR, HORIZONS_MONTHS, LOOKBACK_MONTHS,
    RANDOM_SEED, ROOT, assign_bd_season, compute_metrics
)
from dl_utils import (
    FEATURE_COLS, load_monthly_panel, build_panel_tensors, build_haversine_knn_graph
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cat_mod = load_module("cat_mod", ROOT / "src" / "7_model_catboost.py")
lstm_mod = load_module("lstm_mod", ROOT / "src" / "8_model_lstm.py")
gru_mod = load_module("gru_mod", ROOT / "src" / "9_model_gru.py")
tcn_mod = load_module("tcn_mod", ROOT / "src" / "10_model_tcn.py")
patch_mod = load_module("patch_mod", ROOT / "src" / "11_model_patchtst.py")
sage_mod = load_module("sage_mod", ROOT / "src" / "12_model_graphsage_tcn.py")


def moving_block_bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, block_len: int = 3,
                              n_boot: int = 1000, seed: int = RANDOM_SEED):
    """
    y_true, y_pred: shape [T_months=12, N_units] (সময়ের অক্ষ বরাবর ব্লক রিস্যাম্পলিং)
    """
    rng = np.random.default_rng(seed)
    t_len = y_true.shape[0]
    n_blocks = int(np.ceil(t_len / block_len))
    maes, rmses = [], []

    for _ in range(n_boot):
        starts = rng.integers(0, max(1, t_len - block_len + 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, min(t_len, s + block_len)) for s in starts])[:t_len]
        yt_b = y_true[idx].ravel()
        yp_b = y_pred[idx].ravel()
        err = yp_b - yt_b
        maes.append(np.mean(np.abs(err)))
        rmses.append(np.sqrt(np.mean(err ** 2)))

    return (
        round(float(np.percentile(maes, 2.5)), 4), round(float(np.percentile(maes, 97.5)), 4),
        round(float(np.percentile(rmses, 2.5)), 4), round(float(np.percentile(rmses, 97.5)), 4),
    )


def diebold_mariano_hac(e1: np.ndarray, e2: np.ndarray, lag: int):
    """Paired Diebold-Mariano test on absolute error loss differential d = |e1| - |e2| with Newey-West HAC."""
    d = (np.abs(e1) - np.abs(e2)).astype(float)
    n = len(d)
    d_mean = np.mean(d)
    d_c = d - d_mean

    gamma0 = np.dot(d_c, d_c) / n
    var_sum = gamma0
    for k in range(1, min(lag + 1, n - 1)):
        weight = 1.0 - k / (lag + 1.0)
        cov_k = np.dot(d_c[k:], d_c[:-k]) / n
        var_sum += 2.0 * weight * cov_k

    var_mean = max(var_sum / n, 1e-12)
    dm_stat = float(d_mean / np.sqrt(var_mean))
    p_val = float(2.0 * t_dist.sf(abs(dm_stat), df=n - 1))
    return round(dm_stat, 4), p_val


def collect_saved_predictions(level: str, bundle: dict) -> dict:
    device = torch.device("cpu")
    df = load_monthly_panel(level)
    X, Y, P = bundle["X"], bundle["Y"], bundle["P"]
    T_seq, N, L, F = X.shape
    n_times = int(df["time_idx"].max()) + 1

    pm25_arr = np.full((n_times, N), np.nan, dtype=np.float32)
    uid_to_idx = {u: i for i, u in enumerate(bundle["units"]["unit_id"])}
    pm25_arr[df["time_idx"].values, df["unit_id"].map(uid_to_idx).values] = df["pm25"].values

    preds = {}
    preds["Persistence"] = np.repeat(P[:, :, None], 4, axis=2)

    sn = np.zeros((T_seq, N, 4), dtype=np.float32)
    for si, t in enumerate(range(LOOKBACK_MONTHS - 1, n_times - 1)):
        for hi, h in enumerate(HORIZONS_MONTHS):
            if t + h - 12 >= 0:
                sn[si, :, hi] = pm25_arr[t + h - 12]
    preds["SeasonalNaive12"] = sn

    # CatBoost
    Xf = cat_mod.extract_tabular_features(X.reshape(T_seq * N, L, F))
    cb_p = np.zeros((T_seq * N, 4), dtype=np.float32)
    for hi, h in enumerate(HORIZONS_MONTHS):
        cb = CatBoostRegressor()
        cb.load_model(str(MODEL_DIR / f"catboost_{level}_h{h}.cbm"))
        cb_p[:, hi] = cb.predict(Xf)
    preds["CatBoost"] = cb_p.reshape(T_seq, N, 4)

    # Flat PyTorch Models
    flat_specs = [
        ("LSTM", lstm_mod.LSTMForecaster(F), f"lstm_{level}_best.pt"),
        ("GRU", gru_mod.GRUForecaster(F), f"gru_{level}_best.pt"),
        ("TCN", tcn_mod.TCNForecaster(F), f"tcn_{level}_best.pt"),
        ("PatchTST", patch_mod.PatchTSTForecaster(F), f"patchtst_{level}_best.pt"),
    ]
    X_flat_t = torch.tensor(X.reshape(T_seq * N, L, F), dtype=torch.float32)
    for mname, net, ckpt in flat_specs:
        net.load_state_dict(torch.load(MODEL_DIR / ckpt, map_location=device, weights_only=True))
        net.eval()
        with torch.no_grad():
            preds[mname] = net(X_flat_t).numpy().reshape(T_seq, N, 4)

    # GraphSAGE-TCN
    ei, ew, _ = build_haversine_knn_graph(bundle["units"], k=5)
    gmodel = sage_mod.InductiveGraphSAGETCN(F)
    gmodel.load_state_dict(torch.load(MODEL_DIR / f"graphsage_tcn_{level}_best.pt", map_location=device, weights_only=True))
    gmodel.eval()
    X_t = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        preds["GraphSAGE_TCN"] = np.stack([gmodel(X_t[t], ei, ew).numpy() for t in range(T_seq)], axis=0)

    return preds


def main(level: str):
    print("=" * 75)
    print(f"STEP 14: STATISTICAL INFERENCE, BOOTSTRAP CIs & SEASONAL BREAKDOWN ({level})")
    print("=" * 75)

    bundle = build_panel_tensors(level)
    preds = collect_saved_predictions(level, bundle)
    Y, P, M_te = bundle["Y"], bundle["P"], bundle["mask_test"]

    # ১) Pooled + Unit-Macro Metrics + Moving-Block Bootstrap 95% CIs
    master_rows = []
    for mname, pred_all in preds.items():
        for hi, h in enumerate(HORIZONS_MONTHS):
            m_h = M_te[:, :, hi] > 0  # [T_seq, N]
            # ২০২৪-এর ১২টি টার্গেট মাসের সারিগুলো আলাদা করা
            t_active = np.where(m_h.sum(axis=1) > 0)[0]
            yt_mat = Y[t_active, :, hi]
            yp_mat = pred_all[t_active, :, hi]

            met = compute_metrics(yt_mat.ravel(), yp_mat.ravel(), P[t_active].ravel(), bundle["naive_train_mae"])
            # Unit-macro MAE (প্রতিটি জেলা/উপজেলার আলাদা MAE হিসাব করে তার গড় ও IQR)
            unit_maes = np.mean(np.abs(yp_mat - yt_mat), axis=0)
            mae_lo, mae_hi, rmse_lo, rmse_hi = moving_block_bootstrap_ci(yt_mat, yp_mat)

            met.update({
                "model": mname,
                "horizon_months": h,
                "MAE_CI95_low": mae_lo,
                "MAE_CI95_high": mae_hi,
                "RMSE_CI95_low": rmse_lo,
                "RMSE_CI95_high": rmse_hi,
                "Unit_Macro_MAE_mean": round(float(np.mean(unit_maes)), 4),
                "Unit_Macro_MAE_median": round(float(np.median(unit_maes)), 4),
                "Unit_Macro_MAE_IQR": round(float(np.percentile(unit_maes, 75) - np.percentile(unit_maes, 25)), 4),
            })
            master_rows.append(met)

    df_master = pd.DataFrame(master_rows)
    df_master.to_csv(TAB_DIR / f"master_statistical_summary_{level}.csv", index=False)

    # ২) Diebold-Mariano (DM) Tests with Holm-Bonferroni Correction
    dm_rows = []
    comparisons = [
        ("GraphSAGE_TCN", "SeasonalNaive12"),
        ("GraphSAGE_TCN", "CatBoost"),
        ("GraphSAGE_TCN", "TCN"),
        ("GraphSAGE_TCN", "LSTM"),
        ("LSTM", "SeasonalNaive12"),
        ("LSTM", "CatBoost"),
        ("TCN", "SeasonalNaive12"),
    ]
    for hi, h in enumerate(HORIZONS_MONTHS):
        m_h = M_te[:, :, hi] > 0
        t_active = np.where(m_h.sum(axis=1) > 0)[0]
        yt_seq = Y[t_active, :, hi]
        for m1, m2 in comparisons:
            # প্রতিটি সময়ে সব ইউনিটের গড় এরর সিরিজের ওপর DM test (serial correlation safe)
            e1 = np.mean(preds[m1][t_active, :, hi] - yt_seq, axis=1)
            e2 = np.mean(preds[m2][t_active, :, hi] - yt_seq, axis=1)
            # অথবা পুলড ইউনিট-মাস এরর (lag = max(1, h-1))
            e1_full = (preds[m1][t_active, :, hi] - yt_seq).ravel()
            e2_full = (preds[m2][t_active, :, hi] - yt_seq).ravel()
            dm_stat, p_raw = diebold_mariano_hac(e1_full, e2_full, lag=max(1, h - 1))
            dm_rows.append({
                "horizon_months": h, "model_A": m1, "model_B": m2,
                "mean_abs_diff_A_minus_B": round(float(np.mean(np.abs(e1_full) - np.abs(e2_full))), 4),
                "DM_stat": dm_stat, "p_raw": p_raw
            })

    df_dm = pd.DataFrame(dm_rows)
    _, df_dm["p_holm"], _, _ = multipletests(df_dm["p_raw"].values, method="holm")
    df_dm["p_holm"] = df_dm["p_holm"].round(6)
    df_dm["significant_0.05"] = df_dm["p_holm"] < 0.05
    df_dm.to_csv(TAB_DIR / f"diebold_mariano_tests_{level}.csv", index=False)

    # ৩) ২০২৪-এর ৪টি ঋতুতে (Winter, Pre-monsoon, Monsoon, Post-monsoon) পারফরম্যান্স
    season_rows = []
    for hi, h in enumerate(HORIZONS_MONTHS):
        m_h = M_te[:, :, hi] > 0
        t_active = np.where(m_h.sum(axis=1) > 0)[0]
        # ২০২৪ এর মাসগুলো ১ থেকে ১২ ক্রম অনুসারে (যেহেতু issue_t + h = Jan..Dec 2024)
        for ti in t_active:
            target_month = ((ti + LOOKBACK_MONTHS - 1 + h) % 12) + 1
            seas = assign_bd_season(target_month)
            for mname in ["SeasonalNaive12", "CatBoost", "LSTM", "TCN", "GraphSAGE_TCN"]:
                yt_m = Y[ti, :, hi]
                yp_m = preds[mname][ti, :, hi]
                season_rows.append({
                    "season": seas, "horizon_months": h, "model": mname,
                    "abs_err": np.mean(np.abs(yp_m - yt_m)),
                })
    df_seas = pd.DataFrame(season_rows).groupby(["season", "horizon_months", "model"], as_index=False)["abs_err"].mean().round(4)
    df_seas.to_csv(TAB_DIR / f"seasonal_mae_2024_{level}.csv", index=False)

    # ৪) পেপারের Figure 5: মডেল বনাম হরাইজন (95% CI সহ)
    plot_models = ["SeasonalNaive12", "CatBoost", "LSTM", "GRU", "TCN", "PatchTST", "GraphSAGE_TCN"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for mname in plot_models:
        sub = df_master[df_master["model"] == mname].sort_values("horizon_months")
        ax.errorbar(
            sub["horizon_months"], sub["MAE"],
            yerr=[sub["MAE"] - sub["MAE_CI95_low"], sub["MAE_CI95_high"] - sub["MAE"]],
            marker="o", capsize=4, linewidth=2, label=mname
        )
    ax.set_xticks(HORIZONS_MONTHS)
    ax.set_xlabel("Forecast Horizon (Months Ahead)")
    ax.set_ylabel("Test (2024) MAE (ug/m3) with 95% Block-Bootstrap CI")
    ax.set_title(f"Multi-Horizon PM2.5 Forecasting Performance ({level.capitalize()})")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"fig5_model_horizon_mae_{level}.png", dpi=220)
    plt.close(fig)

    print("\n--- Master Comparison (2024 Test MAE + 95% CI) ---")
    print(df_master[df_master["model"].isin(plot_models)][
        ["model", "horizon_months", "MAE", "MAE_CI95_low", "MAE_CI95_high", "Unit_Macro_MAE_median", "R2"]
    ].to_string(index=False))
    print("\n--- Diebold-Mariano Tests (Holm-Adjusted) ---")
    print(df_dm.to_string(index=False))
    print(f"\n[DONE] Saved tables & Figure 5 to {TAB_DIR} and {FIG_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["districts", "upazilas"], default="districts")
    args = parser.parse_args()
    main(args.level)