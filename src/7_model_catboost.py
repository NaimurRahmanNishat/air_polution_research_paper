import argparse
import numpy as np
from catboost import CatBoostRegressor

from dl_utils import build_panel_tensors, evaluate_and_save_predictions, set_seed
from common import HORIZONS_MONTHS, MODEL_DIR, RANDOM_SEED


def extract_tabular_features(X: np.ndarray) -> np.ndarray:
    """
    X shape: [M, L=12, F=11] -> ল্যাগ, রোলিং গড়/স্ট্যান্ডার্ড ডেভিয়েশন এবং বর্তমান আবহাওয়া তৈরি
    """
    pm_hist = X[:, :, 0]                      # ১২ মাসের PM2.5 [M, 12]
    curr_feats = X[:, -1, 1:]                 # বর্তমান মাসের আবহাওয়া, সময় ও ভূগোল [M, 10]
    roll3_mean = pm_hist[:, -3:].mean(axis=1, keepdims=True)
    roll6_mean = pm_hist[:, -6:].mean(axis=1, keepdims=True)
    roll12_mean = pm_hist.mean(axis=1, keepdims=True)
    roll12_std = pm_hist.std(axis=1, keepdims=True)
    roll12_max = pm_hist.max(axis=1, keepdims=True)
    roll12_min = pm_hist.min(axis=1, keepdims=True)
    return np.concatenate([pm_hist, roll3_mean, roll6_mean, roll12_mean, roll12_std,
                           roll12_max, roll12_min, curr_feats], axis=1)


def main(level: str):
    set_seed()
    bundle = build_panel_tensors(level)
    X, Y = bundle["X"], bundle["Y"]
    T_seq, N, L, F = X.shape

    X_flat = extract_tabular_features(X.reshape(T_seq * N, L, F))
    Y_flat = Y.reshape(T_seq * N, len(HORIZONS_MONTHS))
    M_tr = bundle["mask_train"].reshape(T_seq * N, len(HORIZONS_MONTHS))
    M_va = bundle["mask_val"].reshape(T_seq * N, len(HORIZONS_MONTHS))

    pred_flat = np.zeros_like(Y_flat)

    for hi, h in enumerate(HORIZONS_MONTHS):
        tr_idx = M_tr[:, hi] > 0
        va_idx = M_va[:, hi] > 0
        print(f"Training CatBoost for horizon +{h} month(s) (train={tr_idx.sum():,}, val={va_idx.sum():,})...")

        cb = CatBoostRegressor(
            iterations=1200,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=3.0,
            loss_function="RMSE",
            random_seed=RANDOM_SEED,
            verbose=False,
        )
        cb.fit(X_flat[tr_idx], Y_flat[tr_idx, hi],
               eval_set=(X_flat[va_idx], Y_flat[va_idx, hi]),
               early_stopping_rounds=60)
        cb.save_model(str(MODEL_DIR / f"catboost_{level}_h{h}.cbm"))
        pred_flat[:, hi] = cb.predict(X_flat)

    evaluate_and_save_predictions("CatBoost", level, bundle, pred_flat.reshape(T_seq, N, len(HORIZONS_MONTHS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["districts", "upazilas"], default="districts")
    args = parser.parse_args()
    main(args.level)