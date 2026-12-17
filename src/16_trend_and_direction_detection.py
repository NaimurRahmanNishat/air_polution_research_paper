# src/16_trend_and_direction_detection.py
import importlib.util
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, theilslopes
from sklearn.metrics import accuracy_score, f1_score

from common import PROCESSED_DIR, TAB_DIR, FIG_DIR, HORIZONS_MONTHS, ROOT
from dl_utils import build_panel_tensors


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


stat14 = load_module("stat14", ROOT / "src" / "14_statistical_tests.py")


def analyze_historical_trend(csv_name: str, label: str):
    """১৯৯৮-২০২৪ সাল পর্যন্ত Mann-Kendall Trend Test ও Sen's Slope দিয়ে বাড়া-কমা ডিটেকশন"""
    df = pd.read_csv(PROCESSED_DIR / csv_name)
    annual = df.groupby(["unit_id", "unit_name", "year"], as_index=False)["pm25"].mean()

    # জাতীয় পর্যায়ের সামগ্রিক ট্রেন্ড
    nat_yr = df.groupby("year")["pm25"].mean()
    nat_tau, nat_p = kendalltau(nat_yr.index.values, nat_yr.values)
    nat_slope, _, _, _ = theilslopes(nat_yr.values, nat_yr.index.values)
    early_mean = nat_yr.loc[1998:2002].mean()
    recent_mean = nat_yr.loc[2020:2024].mean()

    print(f"\n=== [PART A] HISTORICAL TREND DETECTION (1998-2024) — {label.upper()} ===")
    print(f"  - National Mean (1998-2002): {early_mean:.2f} -> (2020-2024): {recent_mean:.2f} ug/m3 (Change: {recent_mean - early_mean:+.2f})")
    print(f"  - 2023 Mean: {nat_yr.loc[2023]:.2f} -> 2024 Mean: {nat_yr.loc[2024]:.2f} ug/m3 (1-yr Change: {nat_yr.loc[2024] - nat_yr.loc[2023]:+.2f})")
    print(f"  - National Trend (Sen's Slope): {nat_slope:+.4f} ug/m3 per year | Kendall tau = {nat_tau:.3f} (p = {nat_p:.6f})")

    rows = []
    for uid, grp in annual.groupby("unit_id"):
        grp = grp.sort_values("year")
        yrs = grp["year"].values
        vals = grp["pm25"].values
        tau, p_val = kendalltau(yrs, vals)
        slope, _, _, _ = theilslopes(vals, yrs)
        m_early = float(grp[grp["year"] <= 2002]["pm25"].mean())
        m_late = float(grp[grp["year"] >= 2020]["pm25"].mean())
        m_2023 = float(grp[grp["year"] == 2023]["pm25"].values[0])
        m_2024 = float(grp[grp["year"] == 2024]["pm25"].values[0])

        if p_val < 0.05 and slope > 0:
            status = "Increasing (Significant)"
        elif p_val < 0.05 and slope < 0:
            status = "Decreasing (Significant)"
        elif slope > 0:
            status = "Increasing (Non-sig)"
        else:
            status = "Decreasing (Non-sig)"

        rows.append({
            "unit_id": uid,
            "unit_name": grp["unit_name"].iloc[0],
            "mean_1998_2002": round(m_early, 2),
            "mean_2020_2024": round(m_late, 2),
            "change_early_vs_recent": round(m_late - m_early, 2),
            "mean_2023": round(m_2023, 2),
            "mean_2024": round(m_2024, 2),
            "change_2023_to_2024": round(m_2024 - m_2023, 2),
            "sens_slope_per_yr": round(float(slope), 4),
            "kendall_tau": round(float(tau), 4),
            "p_value": round(float(p_val), 6),
            "trend_status": status,
        })

    df_tr = pd.DataFrame(rows).sort_values("sens_slope_per_yr", ascending=False)
    out_csv = TAB_DIR / f"trend_detection_1998_2024_{label}.csv"
    df_tr.to_csv(out_csv, index=False)

    print("\n  --- Trend Status Counts ---")
    print(df_tr["trend_status"].value_counts().to_string())
    print("\n  --- Top 5 Fastest INCREASING Units (1998-2024) ---")
    print(df_tr[["unit_name", "mean_1998_2002", "mean_2020_2024", "sens_slope_per_yr", "p_value"]].head(5).to_string(index=False))
    print("\n  --- Bottom 5 / Lowest Slope Units (1998-2024) ---")
    print(df_tr[["unit_name", "mean_1998_2002", "mean_2020_2024", "sens_slope_per_yr", "p_value"]].tail(5).to_string(index=False))
    return df_tr


def analyze_forecast_direction_detection(level: str = "districts"):
    """ফোরকাস্টিং মডেলগুলো আগামী ১, ৩, ৬, ১২ মাসে 'বাড়বে নাকি কমবে' কত % ঠিক ধরতে পারছে"""
    print(f"\n=== [PART B] FUTURE INCREASE vs DECREASE DETECTION ACCURACY (TEST 2024, {level}) ===")
    bundle = build_panel_tensors(level)
    preds = stat14.collect_saved_predictions(level, bundle)
    Y, P, M_te = bundle["Y"], bundle["P"], bundle["mask_test"]

    dir_rows = []
    for mname in ["SeasonalNaive12", "CatBoost", "LSTM", "TCN", "GraphSAGE_TCN"]:
        for hi, h in enumerate(HORIZONS_MONTHS):
            m_h = M_te[:, :, hi] > 0
            y_true = Y[:, :, hi][m_h]
            y_pred = preds[mname][:, :, hi][m_h]
            y_curr = P[m_h]

            # বর্তমান মাস t-এর তুলনায় ভবিষ্যতে (t+h) দূষণ বেড়েছে (1) নাকি কমেছে (0)
            true_inc = (y_true > y_curr).astype(int)
            pred_inc = (y_pred > y_curr).astype(int)

            acc = accuracy_score(true_inc, pred_inc) * 100.0
            f1 = f1_score(true_inc, pred_inc, zero_division=0) * 100.0
            dir_rows.append({
                "model": mname,
                "horizon_months": h,
                "actual_increase_pct": round(float(true_inc.mean() * 100), 1),
                "direction_accuracy_pct": round(float(acc), 2),
                "increase_f1_pct": round(float(f1), 2),
            })

    df_dir = pd.DataFrame(dir_rows)
    out_csv = TAB_DIR / f"direction_detection_2024_{level}.csv"
    df_dir.to_csv(out_csv, index=False)

    print("\n  --- Direction Detection Accuracy (%) [Correctly predicting Increase vs Decrease] ---")
    print(df_dir.pivot(index="model", columns="horizon_months", values="direction_accuracy_pct").to_string())
    print(f"\n  Saved tables to {TAB_DIR}")


def plot_trend_summary(df_dist_tr: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    counts = df_dist_tr["trend_status"].value_counts()
    axes[0].bar(counts.index, counts.values, color=["#b22222", "#e07a5f", "#457b9d", "#2a9d8f"][:len(counts)])
    axes[0].set_title("64 Districts: 1998-2024 PM2.5 Trend Classification")
    axes[0].set_ylabel("Number of Districts")
    axes[0].tick_params(axis="x", rotation=20)

    # ২০২৩ বনাম ২০২৪ পরিবর্তন (সবচেয়ে বেশি কমা ও বাড়া জেলা)
    sorted_24 = df_dist_tr.sort_values("change_2023_to_2024")
    show = pd.concat([sorted_24.head(6), sorted_24.tail(6)])
    colors = ["#2a9d8f" if v < 0 else "#b22222" for v in show["change_2023_to_2024"]]
    axes[1].barh(show["unit_name"], show["change_2023_to_2024"], color=colors)
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].set_title("2023 to 2024 PM2.5 Change (Top Decreased vs Increased Districts)")
    axes[1].set_xlabel("Change in Annual Mean PM2.5 (ug/m3)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "trend_increase_decrease_summary.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    df_d = analyze_historical_trend("satpm_districts_monthly_1998_2024.csv", "districts")
    analyze_historical_trend("satpm_upazilas_monthly_1998_2024.csv", "upazilas")
    analyze_forecast_direction_detection("districts")
    plot_trend_summary(df_d)
    print("\n[DONE] Trend & Increase/Decrease Detection complete!")