# recalibrate_quantile.py
# Re-fits the age-conditional calibrator on CN-val scores at a new quantile, no retraining.
# Also stamps the chosen quantile into model/scales.json for reproducibility.

import os, json
import numpy as np
import pandas as pd
from src.longitudinal_model import CalibratorAgeQuantile, AGE_BINS

# -----------------------
# CONSTANTS (edit here)
# -----------------------
EXPERIMENTS_ROOT = "experiments"
NEW_QUANTILE = 0.90        # try 0.80 or 0.75 to boost sensitivity
STAMP_TO_SCALES = True       # write quantile & bins into model/scales.json

# -----------------------
# Utils
# -----------------------

def _find_latest_run(root: str) -> str:
    subs = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    if not subs:
        raise FileNotFoundError(f"No runs found in {root}")
    subs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return subs[0]

# -----------------------
# Main
# -----------------------

def main():
    run_dir = _find_latest_run(EXPERIMENTS_ROOT)
    val_scores_csv = os.path.join(run_dir, "eval_val", "subject_scores.csv")
    model_dir = os.path.join(run_dir, "model")
    os.makedirs(os.path.join(run_dir, "eval_val"), exist_ok=True)

    if not os.path.exists(val_scores_csv):
        raise FileNotFoundError("Run score_val.py first to generate CN-val scores.")

    df = pd.read_csv(val_scores_csv)
    for col in ("score", "age_last"):
        if col not in df.columns:
            raise KeyError(f"Column '{col}' missing in {val_scores_csv}")

    scores = df["score"].values.astype(float)
    ages_last = df["age_last"].values.astype(float)
    if len(scores) == 0:
        raise RuntimeError("No CN-val subjects found in subject_scores.csv")

    # Fit calibrator
    calib = CalibratorAgeQuantile(n_bins=AGE_BINS, quantile=NEW_QUANTILE).fit(scores, ages_last)
    os.makedirs(model_dir, exist_ok=True)
    calib.save(os.path.join(model_dir, "calibrator.pkl"))

    # Per-bin counts for transparency
    bin_edges = calib.bin_edges
    thr = calib.thr_per_bin
    bin_counts = []
    for b in range(len(bin_edges) - 1):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (ages_last >= lo) & (ages_last <= hi if b == len(bin_edges) - 2 else ages_last < hi)
        bin_counts.append(int(mask.sum()))

    summary = {
        "run_dir": run_dir,
        "quantile": NEW_QUANTILE,
        "n_val_subjects": int(len(df)),
        "age_bins": int(AGE_BINS),
        "bin_edges": [float(x) for x in bin_edges],
        "thr_per_bin": [float(x) for x in thr],
        "counts_per_bin": bin_counts,
        "global_thr": float(calib.global_thr),
    }
    with open(os.path.join(run_dir, "eval_val", "recalibration_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Stamp into model/scales.json (non-destructive merge)
    if STAMP_TO_SCALES:
        scales_p = os.path.join(model_dir, "scales.json")
        if os.path.exists(scales_p):
            with open(scales_p, "r") as f:
                scales = json.load(f)
        else:
            scales = {}
        scales.setdefault("calibration", {})
        scales["calibration"].update({
            "quantile": float(NEW_QUANTILE),
            "age_bins": int(AGE_BINS),
            "n_val_subjects": int(len(df)),
            "bin_edges": [float(x) for x in bin_edges],
            "thr_per_bin": [float(x) for x in thr],
            "global_thr": float(calib.global_thr),
        })
        with open(scales_p, "w") as f:
            json.dump(scales, f, indent=2)

    print("[RECAL] Saved new calibrator with quantile", NEW_QUANTILE)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
