# src/4_model_persistence.py
import argparse
import numpy as np
from dl_utils import build_panel_tensors, evaluate_and_save_predictions
from common import HORIZONS_MONTHS


def main(level: str):
    bundle = build_panel_tensors(level)
    P = bundle["P"]  
    pred_all = np.repeat(P[:, :, None], len(HORIZONS_MONTHS), axis=2)
    evaluate_and_save_predictions("Persistence", level, bundle, pred_all)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["districts", "upazilas"], default="districts")
    args = parser.parse_args()
    main(args.level)
    