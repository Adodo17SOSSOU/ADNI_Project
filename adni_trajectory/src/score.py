# score.py
# Loads the latest run (or a fixed one), encodes test subjects, scores them,
# and writes subject-level metrics + CSV.

import os
import json
from typing import Dict

import numpy as np
import pandas as pd
import torch

from src.datasets import (
    set_seed, build_sequence_loader, MIN_SCANS_TEST
)
from src.backbone_ae import AE3D, IN_SHAPE, Z_DIM, CHANNELS, DROPOUT_P
from src.longitudinal_model import LongitudinalCNModel

# -----------------------
# CONSTANTS (edit here)
# -----------------------
RANDOM_SEED = 42
EXPERIMENTS_ROOT = "experiments"
USE_LATEST_RUN = True
RUN_DIR = "experiments/run_YYYYMMDD_HHMMSS"  # used only if USE_LATEST_RUN=False

TEST_CSV = "data/metadata/test.csv"  # CN + AD

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------
# Utils
# -----------------------

def _find_latest_run(root: str) -> str:
    if not os.path.isdir(root):
        raise FileNotFoundError(f"No experiments root at {root}")
    subdirs = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    if not subdirs:
        raise FileNotFoundError(f"No runs found in {root}")
    subdirs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return subdirs[0]

def _encode_subjects(model: AE3D, seq_loader) -> Dict[str, Dict]:
    model.eval()
    out = {}
    with torch.no_grad():
        for batch in seq_loader:
            sid = batch["subject_id"]
            ages = batch["ages"].numpy()
            diags = batch["diagnoses"]
            latents = []
            for img in batch["images"]:
                x = img.unsqueeze(0).to(DEVICE)
                _, z = model(x)
                latents.append(z.squeeze(0).cpu().numpy())
            latents = np.stack(latents, axis=0)
            out[sid] = {"latents": latents, "ages": ages, "diagnoses": np.array(diags, dtype=object)}
    return out

def _subject_label(diagnoses: np.ndarray) -> int:
    # AD if any scan is AD, else CN
    return int(np.any(diagnoses == "AD"))

def _metrics(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray):
    from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, confusion_matrix
    try:
        auroc = float(roc_auc_score(y_true, y_score))
    except Exception:
        auroc = float("nan")
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    sens_ad = float(tp / (tp + fn) if (tp + fn) > 0 else 0.0)   # TPR on AD
    spec_cn = float(tn / (tn + fp) if (tn + fp) > 0 else 0.0)   # TNR on CN
    return {
        "n_subjects": int(len(y_true)),
        "auroc": auroc,
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "sensitivity_AD": sens_ad,
        "specificity_CN": spec_cn,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }

# -----------------------
# Main
# -----------------------

def main():
    set_seed(RANDOM_SEED)

    run_dir = _find_latest_run(EXPERIMENTS_ROOT) if USE_LATEST_RUN else RUN_DIR
    ckpt = os.path.join(run_dir, "checkpoints", "ae_best.pt")
    model_dir = os.path.join(run_dir, "model")
    out_dir = os.path.join(run_dir, "eval")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[SCORE] Using run: {run_dir}")
    print(f"[SCORE] Loading AE: {ckpt}")
    print(f"[SCORE] Loading CN model: {model_dir}")

    # AE backbone
    ae = AE3D(in_channels=IN_SHAPE[0], z_dim=Z_DIM, channels=CHANNELS, dropout_p=DROPOUT_P).to(DEVICE)
    ae.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    ae.eval()

    # CN longitudinal model
    ln = LongitudinalCNModel.load(model_dir)

    # Test subjects (enforce min scans for TEST explicitly)
    seq_loader = build_sequence_loader(TEST_CSV, load_images=True, shuffle=False, min_scans=MIN_SCANS_TEST)
    test_subjects = _encode_subjects(ae, seq_loader)
    if len(test_subjects) == 0:
        raise RuntimeError(f"No test subjects after filtering with MIN_SCANS_TEST={MIN_SCANS_TEST}")

    rows = []
    for sid, d in test_subjects.items():
        y_true = _subject_label(d["diagnoses"])
        res = ln.score_subject(d["latents"], d["ages"])
        rows.append({
            "subject_id": sid,
            "label_true": int(y_true),
            "score": res["score"],
            "score_traj": res["score_traj"],
            "score_res": res["score_res"],
            "threshold": res["threshold"],
            "age_last": res["age_last"],
            "n_scans": res["n_scans"],
            "pred_label": res["pred_label"],
        })

    df = pd.DataFrame(rows).sort_values("score", ascending=False)
    df.to_csv(os.path.join(out_dir, "subject_scores.csv"), index=False)

    y_true = df["label_true"].values.astype(int)
    y_pred = df["pred_label"].values.astype(int)
    y_score = df["score"].values.astype(float)
    m = _metrics(y_true, y_score, y_pred)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
    print("[SCORE] Metrics:", json.dumps(m, indent=2))
    print(f"[SCORE] Wrote: {os.path.join(out_dir, 'subject_scores.csv')} and metrics.json")

if __name__ == "__main__":
    main()
