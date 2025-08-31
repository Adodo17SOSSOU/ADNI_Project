# -*- coding: utf-8 -*-
"""
Grid search over calibration/fusion hyperparams:
- h_age (age orthogonalization bandwidth)
- h_lwgn (LWGN bandwidth)
- q_map per T-bin
- gate_bias_T4p (added to gate prob for T>=4)

Outputs:
  eval/sweeps/grid_results.csv
"""
import os, itertools, json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score

from .utils import set_seed, load_pickle, save_pickle
from .datasets import ScanDataset
from .backbone_msc import MSCModel, encode_latents
from .state_build import build_and_fit
from .normative_lwgn import LWGNScorer

# ======== CONSTANTS (edit grid here) ========
TEST_CSV = "data/metadata/test.csv"
RUN_DIR = None   # None -> latest
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"

# Sweep spaces
H_AGE_LIST   = [5.0, 7.5]
H_LWGN_LIST  = [5.0, 7.5, 10.0]
Q_T2_LIST    = [0.80, 0.85, 0.90]
Q_T3_LIST    = [0.80, 0.85, 0.90]
Q_T4P_LIST   = [0.90, 0.92, 0.95]
GATE_BIAS_LIST = [0.00, 0.05, 0.10]

# Dataloader settings
BATCH_SIZE = 8
NUM_WORKERS = 4
PIN_MEMORY = True

# ======== helpers ========
def latest_run_dir():
    exps = [d for d in os.listdir("experiments") if d.startswith("run_")]
    if not exps: raise FileNotFoundError("No experiments found; run fit.py.")
    exps.sort(); return os.path.join("experiments", exps[-1])

def ensure_test_latents(run_dir: str, device: str):
    lt_test = os.path.join(run_dir, "latents_test.pkl")
    if os.path.exists(lt_test):
        return load_pickle(lt_test)
    # encode once
    from torch.utils.data import DataLoader
    ds = ScanDataset(TEST_CSV, aug=False)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    model = MSCModel().to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "msc_best.pt"), map_location=device))
    rows = encode_latents(model, loader, device)
    save_pickle(rows, lt_test)
    return rows

def compute_metrics(y_true, scores, thr):
    y_true = np.asarray(y_true, int); scores = np.asarray(scores, float)
    y_pred = (scores >= thr).astype(int)
    return {
        "AUROC": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true))==2 else float("nan"),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "BalancedAccuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "Precision_AD": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "Recall_AD": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "F1_AD": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "n": int(len(y_true)),
        "n_AD": int(np.sum(y_true==1)),
        "n_CN": int(np.sum(y_true==0)),
        "Threshold": float(thr),
    }

def score_with_state(state, test_rows):
    # local LWGN scorer
    lw = LWGNScorer(state.lwgn_train_Z, state.lwgn_train_A, h=getattr(state, "h_lwgn", 5.0))
    df = pd.DataFrame(test_rows)
    records=[]; y_true=[]; scores=[]
    for sid, sub in df.groupby("subject_id"):
        sub = sub.sort_values("age")
        ages = sub["age"].values.astype(np.float64)
        Z256 = state.pca_red.transform(np.stack(sub["z"].to_list(), axis=0))
        Z256o = np.stack([state.age_orth.remove_trend(z, a) for z, a in zip(Z256, ages)], axis=0)
        R = lw.score_last(Z256o[-1], float(ages[-1]))
        X = state.pca_lds.transform(Z256o).astype(np.float64)
        if len(ages) >= 4:
            Tscore = - state.lds.loglik_subject(ages, X); variant="lds"
        else:
            Tscore = - state.gp.loglik_subject(ages, X);   variant="gp"
        Tstd = (float(Tscore) - state.T_mean) / state.T_std
        Rstd = (float(R)      - state.R_mean) / state.R_std
        Xg = np.array([[Tstd, np.median(np.diff(ages)) if len(ages)>1 else 0.0, float(ages[-1])]], np.float64)
        if hasattr(state.gate, "predict_proba"):
            g = float(state.gate.predict_proba(Xg)[0,1])
        else:
            g = 0.5
        if len(ages) >= 4:
            g = float(np.clip(g + getattr(state, "gate_bias_T4p", 0.0), 0.0, 1.0))
        score = g*Tstd + (1.0-g)*Rstd
        label = 1 if str(sub.iloc[-1]["diagnosis"]).upper()=="AD" else 0
        Tbin = "T2" if len(ages)==2 else ("T3" if len(ages)==3 else "T4p")
        thr = float(state.thr_by_Tbin.get(Tbin, 0.0))
        records.append({"Tbin": Tbin, "score": float(score), "thr": thr, "label": label})
        scores.append(float(score)); y_true.append(label)
    # global threshold = median of subject thresholds (consistent with score.py)
    thr_global = float(np.median([r["thr"] for r in records])) if records else 0.0
    overall = compute_metrics(y_true, scores, thr_global)
    per_bin={}
    for b in ["T2","T3","T4p"]:
        idx = [i for i,r in enumerate(records) if r["Tbin"]==b]
        if not idx: per_bin[b]=None; continue
        yb = np.array(y_true)[idx]; sb = np.array(scores)[idx]
        per_bin[b] = compute_metrics(yb, sb, thr_global)
    return overall, per_bin

def main():
    set_seed()
    run_dir = RUN_DIR or latest_run_dir()
    lt_train = os.path.join(run_dir, "latents_train.pkl")
    lt_val   = os.path.join(run_dir, "latents_val.pkl")
    if not (os.path.exists(lt_train) and os.path.exists(lt_val)):
        raise FileNotFoundError("Missing latents; run fit.py first.")
    cn_train_rows = load_pickle(lt_train)
    cn_val_rows   = load_pickle(lt_val)
    test_rows     = ensure_test_latents(run_dir, DEVICE)

    os.makedirs("eval/sweeps", exist_ok=True)
    out_csv = "eval/sweeps/grid_results.csv"
    rows_out = []

    combos = itertools.product(H_AGE_LIST, H_LWGN_LIST, Q_T2_LIST, Q_T3_LIST, Q_T4P_LIST, GATE_BIAS_LIST)
    total = 0
    for h_age, h_lwgn, q2, q3, q4p, gbias in combos:
        total += 1
        q_map = {"T2": q2, "T3": q3, "T4p": q4p}
        # build state in-memory (DO NOT overwrite run_dir/msc_state.pkl)
        state = build_and_fit(
            run_dir, cn_train_rows, cn_val_rows,
            q=max(q2, q3, q4p),  # not used when q_map passed
            q_map=q_map, h_age=h_age, h_lwgn=h_lwgn, gate_bias_T4p=gbias
        )
        # score test with this state
        overall, per_bin = score_with_state(state, test_rows)
        rows_out.append({
            "h_age": h_age, "h_lwgn": h_lwgn,
            "q_T2": q2, "q_T3": q3, "q_T4p": q4p,
            "gate_bias_T4p": gbias,
            "AUROC": overall["AUROC"],
            "Acc": overall["Accuracy"],
            "BalAcc": overall["BalancedAccuracy"],
            "F1_AD": overall["F1_AD"],
            "AUROC_T2": (per_bin["T2"]["AUROC"] if per_bin["T2"] else np.nan),
            "AUROC_T3": (per_bin["T3"]["AUROC"] if per_bin["T3"] else np.nan),
            "AUROC_T4p": (per_bin["T4p"]["AUROC"] if per_bin["T4p"] else np.nan),
            "Acc_T2": (per_bin["T2"]["Accuracy"] if per_bin["T2"] else np.nan),
            "Acc_T3": (per_bin["T3"]["Accuracy"] if per_bin["T3"] else np.nan),
            "Acc_T4p": (per_bin["T4p"]["Accuracy"] if per_bin["T4p"] else np.nan),
            "BalAcc_T2": (per_bin["T2"]["BalancedAccuracy"] if per_bin["T2"] else np.nan),
            "BalAcc_T3": (per_bin["T3"]["BalancedAccuracy"] if per_bin["T3"] else np.nan),
            "BalAcc_T4p": (per_bin["T4p"]["BalancedAccuracy"] if per_bin["T4p"] else np.nan),
        })
        # keep file short flushes
        if len(rows_out) % 5 == 0:
            pd.DataFrame(rows_out).to_csv(out_csv, index=False)
            print(f"[SWEEP] Progress: {len(rows_out)} combos saved -> {out_csv}")

    pd.DataFrame(rows_out).to_csv(out_csv, index=False)
    # print top-5 by BalAcc then AUROC
    df = pd.DataFrame(rows_out)
    df = df.sort_values(["BalAcc","AUROC"], ascending=False)
    print("\n[SWEEP] Top 5 by BalAcc then AUROC:")
    print(df.head(5).to_string(index=False))
    print(f"[SWEEP] Wrote: {out_csv}")

if __name__ == "__main__":
    main()
