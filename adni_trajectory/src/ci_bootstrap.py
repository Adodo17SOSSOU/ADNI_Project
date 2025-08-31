# src/ci_bootstrap.py
# Bootstrap 95% CIs for subject-level metrics from the latest run's eval/subject_scores.csv

import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, confusion_matrix

RANDOM_SEED = 42
N_BOOT = 10000
EXPERIMENTS_ROOT = "experiments"
OUT_FILE = "bootstrap_ci.json"

def _find_latest_run(root: str) -> str:
    subs = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    if not subs:
        raise FileNotFoundError(f"No runs in {root}")
    subs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return subs[0]

def _metrics(y_true, y_score, y_pred):
    try:
        auroc = float(roc_auc_score(y_true, y_score))
    except Exception:
        auroc = float("nan")
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    sens = float(tp/(tp+fn)) if (tp+fn)>0 else float("nan")
    spec = float(tn/(tn+fp)) if (tn+fp)>0 else float("nan")
    return dict(auroc=auroc, accuracy=acc, balanced_accuracy=bacc,
                sensitivity_AD=sens, specificity_CN=spec)

def main():
    run_dir = _find_latest_run(EXPERIMENTS_ROOT)
    eval_csv = os.path.join(run_dir, "eval", "subject_scores.csv")
    if not os.path.exists(eval_csv):
        raise FileNotFoundError(f"Not found: {eval_csv}")

    df = pd.read_csv(eval_csv)
    y_true = df["label_true"].values.astype(int)
    y_pred = df["pred_label"].values.astype(int)
    y_score = df["score"].values.astype(float)

    # Point estimate from full sample
    point = _metrics(y_true, y_score, y_pred)

    # Stratified bootstrap (keep counts of pos/neg)
    rng = np.random.default_rng(RANDOM_SEED)
    idx_pos = np.where(y_true==1)[0]
    idx_neg = np.where(y_true==0)[0]
    n_pos, n_neg = len(idx_pos), len(idx_neg)

    M = {"auroc": [], "accuracy": [], "balanced_accuracy": [], "sensitivity_AD": [], "specificity_CN": []}
    for _ in range(N_BOOT):
        samp_pos = rng.choice(idx_pos, size=n_pos, replace=True)
        samp_neg = rng.choice(idx_neg, size=n_neg, replace=True)
        samp = np.concatenate([samp_pos, samp_neg])
        m = _metrics(y_true[samp], y_score[samp], y_pred[samp])
        for k in M.keys():
            M[k].append(m[k])

    ci = {}
    for k, vals in M.items():
        arr = np.array(vals, dtype=float)
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        ci[k] = {"lo": float(lo), "hi": float(hi)}

    out = {"run_dir": run_dir, "n_subjects": int(len(y_true)), "point": point, "ci95": ci}
    with open(os.path.join(run_dir, "eval", OUT_FILE), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
