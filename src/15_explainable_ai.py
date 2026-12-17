# src/15_explainable_ai.py
import argparse
import importlib.util
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from captum.attr import IntegratedGradients
from catboost import CatBoostRegressor

from common import MODEL_DIR, XAI_DIR, HORIZONS_MONTHS, RANDOM_SEED, ROOT
from dl_utils import FEATURE_COLS, build_panel_tensors, build_haversine_knn_graph, set_seed


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cat_mod = load_module("cat_mod", ROOT / "src" / "7_model_catboost.py")
lstm_mod = load_module("lstm_mod", ROOT / "src" / "8_model_lstm.py")
sage_mod = load_module("sage_mod", ROOT / "src" / "12_model_graphsage_tcn.py")

CAT_FEATURE_NAMES = (
    [f"PM25_lag{k}" for k in range(11, -1, -1)]
    + [
        "PM25_roll3_mean", "PM25_roll6_mean", "PM25_roll12_mean",
        "PM25_roll12_std", "PM25_roll12_max", "PM25_roll12_min",
    ]
    + FEATURE_COLS[1:]
)

FEATURE_FAMILY_MAP = {
    "pm25": "PM2.5 History",
    "temp_mean_C": "Meteorology",
    "rh_mean_pct": "Meteorology",
    "precip_total_mm": "Meteorology",
    "wind_speed_ms": "Meteorology",
    "solar_rad_MJm2": "Meteorology",
    "pressure_msl_hPa": "Meteorology",
    "month_sin": "Seasonal Time",
    "month_cos": "Seasonal Time",
    "lat": "Geography",
    "lon": "Geography",
}


def run_treeshap_catboost(level: str, bundle: dict):
    print("\n[1/3] Running TreeSHAP for CatBoost...")
    X, M_te = bundle["X"], bundle["mask_test"]
    T_seq, N, L, F = X.shape
    X_tab = cat_mod.extract_tabular_features(X.reshape(T_seq * N, L, F))

    rows = []
    for hi, h in enumerate(HORIZONS_MONTHS):
        m_idx = (M_te[:, :, hi] > 0).reshape(-1)
        X_sub = X_tab[m_idx]
        cb = CatBoostRegressor()
        cb.load_model(str(MODEL_DIR / f"catboost_{level}_h{h}.cbm"))

        explainer = shap.TreeExplainer(cb)
        shap_vals = explainer.shap_values(X_sub)
        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        for fname, val in zip(CAT_FEATURE_NAMES, mean_abs):
            rows.append({
                "horizon_months": h,
                "feature": fname,
                "mean_abs_shap": round(float(val), 4),
            })

        if h in [1, 12]:
            plt.figure(figsize=(8, 6))
            shap.summary_plot(
                shap_vals,
                features=X_sub,
                feature_names=CAT_FEATURE_NAMES,
                show=False,
                max_display=12,
            )
            plt.title(f"CatBoost TreeSHAP Beeswarm (Horizon +{h} month(s), {level})")
            plt.tight_layout()
            plt.savefig(XAI_DIR / f"treeshap_beeswarm_h{h}_{level}.png", dpi=200)
            plt.close()

    df_shap = pd.DataFrame(rows)
    df_shap.to_csv(XAI_DIR / f"treeshap_importance_{level}.csv", index=False)

    print("  --- Top 5 CatBoost Features (TreeSHAP) for Horizon +1m & +12m ---")
    top_shap = (
        df_shap[df_shap["horizon_months"].isin([1, 12])]
        .sort_values(["horizon_months", "mean_abs_shap"], ascending=[True, False])
        .groupby("horizon_months")
        .head(5)
    )
    print(top_shap.to_string(index=False))
    print(f"  -> Saved TreeSHAP CSV & beeswarm plots to {XAI_DIR}")


def run_integrated_gradients_dl(level: str, bundle: dict):
    print("\n[2/3] Running Captum Integrated Gradients for LSTM & GraphSAGE-TCN...")
    device = torch.device("cpu")
    X, M_te, M_tr = bundle["X"], bundle["mask_test"], bundle["mask_train"]
    T_seq, N, L, F = X.shape

    # Training-set median baseline (রোডম্যাপ ৯.২ অনুযায়ী)
    tr_active = M_tr.sum(axis=-1) > 0
    X_tr_flat = X[tr_active]
    med_baseline_flat = torch.tensor(np.median(X_tr_flat, axis=0, keepdims=True), dtype=torch.float32)

    # ১) LSTM Integrated Gradients (Test 2024 স্যাম্পল থেকে ৩০০টি প্রতিনিধি স্যাম্পল)
    lstm_net = lstm_mod.LSTMForecaster(F)
    lstm_net.load_state_dict(torch.load(MODEL_DIR / f"lstm_{level}_best.pt", map_location=device, weights_only=True))
    lstm_net.eval()

    te_active = M_te.sum(axis=-1) > 0
    X_te_flat = X[te_active]
    rng = np.random.default_rng(RANDOM_SEED)
    sel = rng.choice(len(X_te_flat), size=min(300, len(X_te_flat)), replace=False)
    X_samp = torch.tensor(X_te_flat[sel], dtype=torch.float32)
    base_samp = med_baseline_flat.repeat(len(X_samp), 1, 1)

    ig_lstm = IntegratedGradients(lstm_net)
    ig_rows = []
    for hi, h in enumerate(HORIZONS_MONTHS):
        attr = ig_lstm.attribute(X_samp, baselines=base_samp, target=hi, n_steps=32).detach().numpy()
        feat_imp = np.mean(np.sum(np.abs(attr), axis=1), axis=0)
        for fname, val in zip(FEATURE_COLS, feat_imp):
            ig_rows.append({
                "model": "LSTM",
                "horizon_months": h,
                "feature": fname,
                "family": FEATURE_FAMILY_MAP[fname],
                "mean_abs_ig": round(float(val), 4),
            })

    # ২) GraphSAGE-TCN Integrated Gradients
    ei, ew, _ = build_haversine_knn_graph(bundle["units"], k=5)
    gmodel = sage_mod.InductiveGraphSAGETCN(F)
    gmodel.load_state_dict(torch.load(MODEL_DIR / f"graphsage_tcn_{level}_best.pt", map_location=device, weights_only=True))
    gmodel.eval()

    def sage_forward(x_in):
        return gmodel(x_in, ei, ew)

    ig_sage = IntegratedGradients(sage_forward)
    base_node = med_baseline_flat.repeat(N, 1, 1)
    te_t_idx = np.where(M_te.sum(axis=(1, 2)) > 0)[0]

    for hi, h in enumerate(HORIZONS_MONTHS):
        acc = np.zeros(F, dtype=float)
        cnt = 0
        for t in te_t_idx[::2]:
            xt = torch.tensor(X[t], dtype=torch.float32)
            attr = ig_sage.attribute(xt, baselines=base_node, target=hi, n_steps=24).detach().numpy()
            acc += np.mean(np.sum(np.abs(attr), axis=1), axis=0)
            cnt += 1
        acc /= max(1, cnt)
        for fname, val in zip(FEATURE_COLS, acc):
            ig_rows.append({
                "model": "GraphSAGE_TCN",
                "horizon_months": h,
                "feature": fname,
                "family": FEATURE_FAMILY_MAP[fname],
                "mean_abs_ig": round(float(val), 4),
            })

    df_ig = pd.DataFrame(ig_rows)
    df_ig.to_csv(XAI_DIR / f"integrated_gradients_{level}.csv", index=False)

    # Family-level তুলনামূলক টেবিল ও চার্ট
    fam = df_ig.groupby(["model", "horizon_months", "family"], as_index=False)["mean_abs_ig"].sum()
    fam["pct"] = fam.groupby(["model", "horizon_months"])["mean_abs_ig"].transform(lambda s: s / s.sum() * 100.0)
    fam.to_csv(XAI_DIR / f"xai_feature_family_pct_{level}.csv", index=False)

    print("\n  --- Integrated Gradients Feature-Family Attribution (%) ---")
    print(fam.pivot(index=["model", "horizon_months"], columns="family", values="pct").round(1).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, mname in zip(axes, ["LSTM", "GraphSAGE_TCN"]):
        piv = fam[fam["model"] == mname].pivot(index="horizon_months", columns="family", values="pct")
        piv.plot(kind="bar", stacked=True, ax=ax, colormap="Set2")
        ax.set_title(f"{mname}: Feature-Family Attribution (%)")
        ax.set_xlabel("Horizon (Months)")
        ax.set_ylabel("Relative Attribution (%)")
    plt.tight_layout()
    plt.savefig(XAI_DIR / f"fig9_ig_feature_family_{level}.png", dpi=200)
    plt.close(fig)
    print(f"  -> Saved Integrated Gradients CSV & Figure 9 to {XAI_DIR}")


def run_grouped_permutation_importance(level: str, bundle: dict):
    print("\n[3/3] Running Grouped Permutation Importance Cross-Check (GraphSAGE-TCN)...")
    set_seed()
    device = torch.device("cpu")
    X, Y, M_te = bundle["X"], bundle["Y"], bundle["mask_test"]
    F = X.shape[-1]

    ei, ew, _ = build_haversine_knn_graph(bundle["units"], k=5)
    gmodel = sage_mod.InductiveGraphSAGETCN(F)
    gmodel.load_state_dict(torch.load(MODEL_DIR / f"graphsage_tcn_{level}_best.pt", map_location=device, weights_only=True))
    gmodel.eval()

    def eval_mae(x_arr):
        with torch.no_grad():
            p = np.stack([gmodel(torch.tensor(x_arr[t], dtype=torch.float32), ei, ew).numpy() for t in range(len(x_arr))], axis=0)
        maes = {}
        for hi, h in enumerate(HORIZONS_MONTHS):
            m = M_te[:, :, hi] > 0
            maes[h] = float(np.mean(np.abs(p[:, :, hi][m] - Y[:, :, hi][m])))
        return maes

    base_mae = eval_mae(X)
    groups = {
        "PM2.5_History": [0],
        "Meteorology_All": [1, 2, 3, 4, 5, 6],
        "Seasonal_Time": [7, 8],
        "Static_Geography": [9, 10],
    }

    rng = np.random.default_rng(RANDOM_SEED)
    perm_rows = []
    for gname, cols in groups.items():
        X_perm = X.copy()
        if gname == "Static_Geography":
            # ভৌগোলিক স্থানাঙ্ক (lat/lon) সময়ের সাথে বদলায় না, তাই নোড/জেলা অক্ষ (axis=1) বরাবর পারমিউট করা হচ্ছে
            node_order = rng.permutation(X_perm.shape[1])
            X_perm[:, :, :, cols] = X_perm[:, node_order, :, :][:, :, :, cols]
        else:
            perm_order = rng.permutation(X_perm.shape[0])
            X_perm[:, :, :, cols] = X_perm[perm_order][:, :, :, cols]

        p_mae = eval_mae(X_perm)
        for h in HORIZONS_MONTHS:
            perm_rows.append({
                "group": gname,
                "horizon_months": h,
                "base_MAE": round(base_mae[h], 4),
                "permuted_MAE": round(p_mae[h], 4),
                "delta_MAE_increase": round(p_mae[h] - base_mae[h], 4),
            })

    df_perm = pd.DataFrame(perm_rows)
    df_perm.to_csv(XAI_DIR / f"grouped_permutation_importance_{level}.csv", index=False)
    print("\n--- Grouped Permutation Importance (Delta MAE Increase) ---")
    print(df_perm.pivot(index="group", columns="horizon_months", values="delta_MAE_increase").to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["districts", "upazilas"], default="districts")
    args = parser.parse_args()
    bundle = build_panel_tensors(args.level)
    run_treeshap_catboost(args.level, bundle)
    run_integrated_gradients_dl(args.level, bundle)
    run_grouped_permutation_importance(args.level, bundle)
    print(f"\n[DONE] All XAI analyses saved to {XAI_DIR}")