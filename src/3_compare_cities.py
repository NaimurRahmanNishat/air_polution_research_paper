# src/3_compare_cities.py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import PROCESSED_DIR, AUDIT_DIR, FIG_DIR, TAB_DIR, RESULTS_DIR


def main():
    print("=" * 75)
    print("STEP 3: SATPM2.5 (1998-2024) CHECK-UP & DISTRICT/UPAZILA COMPARISON")
    print("=" * 75)

    df_dist = pd.read_csv(PROCESSED_DIR / "satpm_districts_monthly_1998_2024.csv")
    df_upz = pd.read_csv(PROCESSED_DIR / "satpm_upazilas_monthly_1998_2024.csv")

    w_cols = [
        "temp_mean_C", "rh_mean_pct", "precip_total_mm",
        "wind_speed_ms", "solar_rad_MJm2", "pressure_msl_hPa"
    ]

    print("\n[CHECK 1] 64 Districts (ADM2) Dataset Summary:")
    print(f"  - Unique Districts : {df_dist['unit_name'].nunique()}")
    print(f"  - Years / Months   : {df_dist['year'].min()}-{df_dist['year'].max()} ({df_dist['year_month'].nunique()} unique months)")
    print(f"  - Total Rows       : {len(df_dist):,}")
    print(f"  - Missing PM2.5    : {df_dist['pm25'].isna().sum()}")
    print(f"  - Missing Weather  : {df_dist[w_cols].isna().sum().sum()} cells")

    print("\n[CHECK 2] All Upazilas (ADM3) Dataset Summary:")
    print(f"  - Unique Upazilas  : {df_upz['unit_name'].nunique()} (unique IDs: {df_upz['unit_id'].nunique()})")
    print(f"  - Total Rows       : {len(df_upz):,}")
    print(f"  - Missing PM2.5    : {df_upz['pm25'].isna().sum()}")
    print(f"  - Missing Weather  : {df_upz[w_cols].isna().sum().sum()} cells")

    print("\n[CHECK 3] Split Verification (Upazila Dataset):")
    for sp in ["train", "val", "test"]:
        sub = df_upz[df_upz["split"] == sp]
        print(
            f"  - {sp:<6}: {sub['year'].min()}-{sub['year'].max()} | "
            f"{sub['year_month'].nunique():3d} months | {len(sub):,} rows | "
            f"mean PM2.5 = {sub['pm25'].mean():.2f}"
        )

    sub_21_22 = df_upz[df_upz["year"].isin([2021, 2022])]
    print(f"  * (Note) 2021-2022 subset alone has {sub_21_22['year_month'].nunique()} months/unit ({len(sub_21_22):,} rows).")

    dist_summary = (
        df_dist.groupby("unit_name")
        .agg(
            mean_pm25=("pm25", "mean"),
            max_pm25=("pm25", "max"),
            min_pm25=("pm25", "min"),
            pm25_2024=("pm25", lambda s: s[df_dist.loc[s.index, "year"] == 2024].mean()),
        )
        .round(2)
        .sort_values("mean_pm25", ascending=False)
    )
    dist_summary.to_csv(TAB_DIR / "district_pm25_summary_1998_2024.csv")

    season_summary = df_upz.groupby("season")["pm25"].agg(["count", "mean", "std", "min", "max"]).round(2)
    season_summary.to_csv(TAB_DIR / "upazila_seasonal_pm25_summary.csv")
    print("\n[CHECK 4] Seasonal PM2.5 Summary (All Upazilas, 1998-2024):")
    print(season_summary.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    yearly = df_upz.groupby("year")["pm25"].mean()
    axes[0].plot(yearly.index, yearly.values, marker="o", color="#1f4e79", linewidth=2)
    axes[0].axvspan(2023 - 0.4, 2023 + 0.4, color="orange", alpha=0.2, label="Val (2023)")
    axes[0].axvspan(2024 - 0.4, 2024 + 0.4, color="red", alpha=0.2, label="Test (2024)")
    axes[0].set_title("Bangladesh National Upazila-Mean SatPM2.5 (1998-2024)")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("PM2.5 (ug/m3)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    top10 = dist_summary.head(10)
    axes[1].barh(top10.index[::-1], top10["mean_pm25"][::-1], color="#b22222", alpha=0.85)
    axes[1].set_title("Top 10 Highest-PM2.5 Districts (1998-2024 Mean)")
    axes[1].set_xlabel("Mean PM2.5 (ug/m3)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "satpm_1998_2024_overview.png", dpi=200)
    plt.close(fig)

    status_file = AUDIT_DIR / "DATA_CHECKUP_STATUS.txt"
    with open(status_file, "w", encoding="utf-8") as f:
        f.write(f"SatPM V6GL03 | Districts: {df_dist['unit_name'].nunique()} | Upazilas: {df_upz['unit_name'].nunique()}\n")
        f.write(f"Years: {df_upz['year'].min()}-{df_upz['year'].max()} ({df_upz['year_month'].nunique()} months)\n")
        f.write(f"Missing PM2.5: {df_upz['pm25'].isna().sum()} | Missing Weather: {df_upz[w_cols].isna().sum().sum()}\n")

    print(f"\n[DONE] Check-up completed! All reports & plots saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
