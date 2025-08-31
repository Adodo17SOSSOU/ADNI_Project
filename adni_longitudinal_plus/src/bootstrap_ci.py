# -*- coding: utf-8 -*-
"""
Compute 95% stratified bootstrap CIs from the latest subject_scores.csv.
Outputs: eval/latest/bootstrap_ci.json
Edit constants at the top if needed.
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, f1_score

# ======== CONSTANTS ========
INPUT_CSV = "eval/latest/subject_scores.csv"
OUT_JSON  = "eval/latest/bootstrap_ci.json"
N_BOOT    = 2000
SEED      = 123

def compute_metrics(y_true, scores, thr):
    y_true = np.asarray(y_true, int); scores = np.asarray(scores, float)
    y_pred = (scores >= thr).astype(int)
    sens = float(np.sum((y_true==1)&(y_pred==1)) / max(1, np.sum(y_true==1)))
    spec = float(np.sum((y_true==0)&(y_pred==0)) / max(1, np.sum(y_true==0)))
    out = {
        "AUROC": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true))==2 else float("nan"),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "BalancedAccuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "F1_AD": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "Sensitivity_AD": sens,
        "Specificity_CN": spec,
        "n": int(len(y_true)),
        "n_AD": int(np.sum(y_true==1)),
        "n_CN": int(np.sum(y_true==0)),
        "Threshold": float(thr),
    }
    return out

def strat_boot(y, s, thr, B=N_BOOT, seed=SEED):
    rng = np.random.RandomState(seed)
    y = np.asarray(y, int); s = np.asarray(s, float)
    idx_cn = np.where(y==0)[0]; idx_ad = np.where(y==1)[0]
    def _vecmetrics(ii):
        yy, ss = y[ii], s[ii]
        m = compute_metrics(yy, ss, thr)
        return [m["AUROC"], m["Accuracy"], m["BalancedAccuracy"], m["F1_AD"], m["Sensitivity_AD"], m["Specificity_CN"]]
    base = _vecmetrics(np.arange(len(y)))
    boots=[]
    for _ in range(B):
        s_cn = rng.choice(idx_cn, size=len(idx_cn), replace=True) if len(idx_cn)>0 else np.array([], int)
        s_ad = rng.choice(idx_ad, size=len(idx_ad), replace=True) if len(idx_ad)>0 else np.array([], int)
        ii = np.concatenate([s_cn, s_ad])
        boots.append(_vecmetrics(ii))
    boots = np.array(boots, float)
    lo = np.percentile(boots, 2.5, axis=0).tolist()
    hi = np.percentile(boots, 97.5, axis=0).tolist()
    keys = ["AUROC","Accuracy","BalancedAccuracy","F1_AD","Sensitivity_AD","Specificity_CN"]
    return {k: [base[i], lo[i], hi[i]] for i,k in enumerate(keys)}

def main():
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"Missing {INPUT_CSV}. Run score.py first.")
    df = pd.read_csv(INPUT_CSV)
    y = (df["label_true"].astype(int)).to_numpy()
    scores = df["score"].astype(float).to_numpy()
    # global threshold = median of per-subject thresholds (same as score.py)
    thr_global = float(np.median(df["threshold"].astype(float).to_numpy())) if len(df)>0 else 0.0

    overall = compute_metrics(y, scores, thr_global)
    overall_ci = strat_boot(y, scores, thr_global)

    # per T-bin
    out = {"Overall_point": overall, "Overall_CI95": overall_ci, "PerTbin": {}}
    for tbin in ["T2","T3","T4p"]:
        mask = (df["n_scans"].map(lambda T: "T2" if T==2 else ("T3" if T==3 else "T4p")) == tbin).to_numpy()
        if mask.sum()==0:
            out["PerTbin"][tbin] = None
            continue
        yb = y[mask]; sb = scores[mask]
        mb = compute_metrics(yb, sb, thr_global)
        cb = strat_boot(yb, sb, thr_global)
        out["PerTbin"][tbin] = {"point": mb, "CI95": cb}

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[BOOT] Wrote: {OUT_JSON}")
    print(f"[BOOT] Overall AUROC {overall['AUROC']:.3f}, BalAcc {overall['BalancedAccuracy']:.3f}, "
          f"Acc {overall['Accuracy']:.3f}, F1_AD {overall['F1_AD']:.3f}")

if __name__ == "__main__":
    main()
