# src/6_model_sarimax.py
import argparse
import warnings
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from dl_utils import load_monthly_panel, build_panel_tensors, evaluate_and_save_predictions
from common import LOOKBACK_MONTHS, HORIZONS_MONTHS, TRAIN_END_YEAR

warnings.filterwarnings("ignore")


def main(level: str):
    df = load_monthly_panel(level)
    bundle = build_panel_tensors(level)
    units = bundle["units"]
    n_units = len(units)
    n_times = int(df["time_idx"].max()) + 1
    T_seq = bundle["X"].shape[0]

    pred_all = np.full((T_seq, n_units, len(HORIZONS_MONTHS)), np.nan, dtype=np.float32)

    print(f"Fitting SARIMAX(1,0,1)(1,0,1,12) per unit on Train (1998-{TRAIN_END_YEAR}) for {n_units} {level}...")
    for u_idx, uid in enumerate(units["unit_id"]):
        sub = df[df["unit_id"] == uid].sort_values("time_idx")
        y_full = sub["pm25"].values.astype(float)
        train_end_idx = int(sub[sub["year"] <= TRAIN_END_YEAR]["time_idx"].max()) + 1

        try:
            model = SARIMAX(y_full[:train_end_idx], order=(1, 0, 1), seasonal_order=(1, 0, 1, 12),
                            enforce_stationarity=False, enforce_invertibility=False)
            fit_res = model.fit(disp=False)

            for seq_i, t in enumerate(range(LOOKBACK_MONTHS - 1, n_times - 1)):
                if t + 1 < train_end_idx and t + 12 < train_end_idx:
                    continue  
                applied = fit_res.apply(y_full[:t + 1])
                fc = applied.forecast(steps=12)
                for hi, h in enumerate(HORIZONS_MONTHS):
                    pred_all[seq_i, u_idx, hi] = float(fc[h - 1])
        except Exception:
            pass

        if (u_idx + 1) % 20 == 0 or (u_idx + 1) == n_units:
            print(f"  -> Processed {u_idx + 1}/{n_units} units...")

    evaluate_and_save_predictions("SARIMAX", level, bundle, pred_all)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["districts", "upazilas"], default="districts")
    args = parser.parse_args()
    main(args.level)
    