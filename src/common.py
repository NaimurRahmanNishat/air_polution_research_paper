# src/common.py
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SATPM_DIR = RAW_DIR / "satpm_v6gl03"
BOUNDARY_DIR = RAW_DIR / "boundaries"
WEATHER_DIR = RAW_DIR / "weather"
PROCESSED_DIR = DATA_DIR / "processed"

RESULTS_DIR = ROOT / "results"
AUDIT_DIR = RESULTS_DIR / "audit"
FIG_DIR = RESULTS_DIR / "figures"
TAB_DIR = RESULTS_DIR / "tables"
MODEL_DIR = RESULTS_DIR / "models"
XAI_DIR = RESULTS_DIR / "xai"

for _d in [SATPM_DIR, BOUNDARY_DIR, WEATHER_DIR, PROCESSED_DIR,
           AUDIT_DIR, FIG_DIR, TAB_DIR, MODEL_DIR, XAI_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

START_YEAR = 1998
END_YEAR = 2024

TRAIN_START_YEAR = 1998
TRAIN_END_YEAR = 2022
VAL_YEAR = 2023
TEST_YEAR = 2024

LOOKBACK_MONTHS = 12
HORIZONS_MONTHS = [1, 3, 6, 12]
RANDOM_SEED = 42


def assign_bd_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Pre-monsoon"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-monsoon"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_pers: np.ndarray = None,
                    y_naive_train_mae: float = None) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_t, y_p = y_true[mask], y_pred[mask]

    err = y_p - y_t
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mbe = float(np.mean(err))

    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan

    denom = np.abs(y_t) + np.abs(y_p)
    smape = float(np.mean(np.where(denom > 1e-6, 200.0 * np.abs(err) / denom, 0.0)))
    mase = float(mae / y_naive_train_mae) if (y_naive_train_mae and y_naive_train_mae > 0) else np.nan

    skill = np.nan
    if y_pers is not None:
        y_pr = np.asarray(y_pers, dtype=float)[mask]
        pers_mae = float(np.mean(np.abs(y_pr - y_t)))
        if pers_mae > 0:
            skill = float(1.0 - mae / pers_mae)

    return {
        "n": int(len(y_t)),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "MBE": round(mbe, 4),
        "MASE": round(mase, 4) if not np.isnan(mase) else np.nan,
        "sMAPE": round(smape, 4),
        "Skill_vs_Pers": round(skill, 4) if not np.isnan(skill) else np.nan,
    }
