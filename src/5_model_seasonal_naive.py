# src/5_model_seasonal_naive.py
import argparse
import numpy as np
from dl_utils import load_monthly_panel, build_panel_tensors, evaluate_and_save_predictions
from common import LOOKBACK_MONTHS, HORIZONS_MONTHS


def main(level: str):
    df = load_monthly_panel(level)
    bundle = build_panel_tensors(level)
    units = bundle["units"]
    n_units = len(units)
    n_times = int(df["time_idx"].max()) + 1

    pm25_arr = np.full((n_times, n_units), np.nan, dtype=np.float32)
    uid_to_idx = {uid: i for i, uid in enumerate(units["unit_id"])}
    pm25_arr[df["time_idx"].values, df["unit_id"].map(uid_to_idx).values] = df["pm25"].values

    T_seq = bundle["X"].shape[0]
    pred_all = np.zeros((T_seq, n_units, len(HORIZONS_MONTHS)), dtype=np.float32)

    for seq_i, t in enumerate(range(LOOKBACK_MONTHS - 1, n_times - 1)):
        for hi, h in enumerate(HORIZONS_MONTHS):
            ref_t = t + h - 12
            if 0 <= ref_t < n_times:
                pred_all[seq_i, :, hi] = pm25_arr[ref_t, :]

    evaluate_and_save_predictions("SeasonalNaive12", level, bundle, pred_all)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["districts", "upazilas"], default="districts")
    args = parser.parse_args()
    main(args.level)
    