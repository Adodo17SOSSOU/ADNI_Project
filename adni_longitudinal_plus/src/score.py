# -*- coding: utf-8 -*-
"""
Score TEST with MSC+LWGN+LDS using CN-train standardizers and per-T-bin calibrator.
Applies optional gate bias for T>=4 saved in state.
"""
import os, json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score

from .utils import set_seed, save_json, load_pickle, EVAL_DIR
from .datasets import ScanDataset
from .backbone_msc import MSCModel, encode_latents
from .state_build import load_state, build_and_fit
from .normative_lwgn import LWGNScorer

# ======== CONSTANTS ========
TEST_CSV = "data/metadata/test.csv"
RUN_DIR  = None
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
EVAL_SUBDIR = "latest"
BATCH_SIZE = 8
NUM_WORKERS = 4
PIN_MEMORY = True

def latest_run_dir():
    exps = [d for d in os.listdir("experiments") if d.startswith("run_")]
    if not exps: raise FileNotFoundError("No experiments found; run fit.py.")
    exps.sort(); return os.path.join("experiments", exps[-1])

def ensure_state(run_dir: str):
    state_pkl = os.path.join(run_dir, "msc_state.pkl")
    if os.path.exists(state_pkl): return
    lt_train = os.path.join(run_dir, "latents_train.pkl")
    lt_val   = os.path.join(run_dir, "latents_val.pkl")
    if not (os.path.exists(lt_train) and os.path.exists(lt_val)):
        raise FileNotFoundError("Missing state and latents; run fit.py.")
    print("[SCORE] msc_state.pkl not found — rebuilding from saved latents...")
    build_and_fit(run_dir, load_pickle(lt_train), load_pickle(lt_val))

def compute_block(y_true, scores, thr):
    y_true = np.asarray(y_true, int)
    scores = np.asarray(scores, float)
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

def main():
    set_seed()
    run_dir = RUN_DIR or latest_run_dir()
    os.makedirs(EVAL_DIR, exist_ok=True)
    out_dir = os.path.join(EVAL_DIR, EVAL_SUBDIR); os.makedirs(out_dir, exist_ok=True)
    print(f"[SCORE] Using run dir: {run_dir}")

    ensure_state(run_dir)
    S = load_state(run_dir)

    # Encoder
    model = MSCModel().to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(run_dir, "msc_best.pt"), map_location=DEVICE))

    # Encode test
    test_ds = ScanDataset(TEST_CSV, aug=False)
    from torch.utils.data import DataLoader
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    rows = encode_latents(model, test_loader, DEVICE)

    # Scorer (LWGN) using CN-train bank
    lw = LWGNScorer(S.lwgn_train_Z, S.lwgn_train_A, h=getattr(S, "h_lwgn", 5.0))

    # Per-subject
    records = []; y_true=[]; scores=[]
    for sid, sub in pd.DataFrame(rows).groupby("subject_id"):
        sub = sub.sort_values("age")
        ages = sub["age"].values.astype(np.float64)
        # z512 -> z256 -> age-orth
        Z256 = S.pca_red.transform(np.stack(sub["z"].to_list(), axis=0))
        Z256o = np.stack([S.age_orth.remove_trend(z, a) for z, a in zip(Z256, ages)], axis=0)
        # residual (LWGN) on last
        R = lw.score_last(Z256o[-1], float(ages[-1]))
        # trajectory
        X = S.pca_lds.transform(Z256o).astype(np.float64)  # [T,K]
        if len(ages) >= 4:
            Tscore = - S.lds.loglik_subject(ages, X); variant = "lds"
        else:
            Tscore = - S.gp.loglik_subject(ages, X);  variant = "gp"

        # ---- Standardize using CN-train stats from state ----
        Tstd = (float(Tscore) - S.T_mean) / S.T_std
        Rstd = (float(R)      - S.R_mean) / S.R_std

        # gate (+ optional bias for T>=4)
        Xg = np.array([[Tstd, np.median(np.diff(ages)) if len(ages)>1 else 0.0, float(ages[-1])]], np.float64)
        if hasattr(S.gate, "predict_proba"):
            g = float(S.gate.predict_proba(Xg)[0,1])
        else:
            g = 0.5
        if len(ages) >= 4:
            g = float(np.clip(g + getattr(S, "gate_bias_T4p", 0.0), 0.0, 1.0))
        score = g*Tstd + (1.0-g)*Rstd

        # per-T-bin calibrated threshold
        Tbin = "T2" if len(ages)==2 else ("T3" if len(ages)==3 else "T4p")
        thr = float(S.thr_by_Tbin.get(Tbin, 0.0))

        # label
        label = 1 if str(sub.iloc[-1]["diagnosis"]).upper()=="AD" else 0
        records.append({
            "subject_id": sid,
            "label_true": label,
            "score": float(score),
            "score_traj": float(Tstd),
            "score_res": float(Rstd),
            "threshold": float(thr),
            "age_last": float(ages[-1]),
            "n_scans": int(len(ages)),
            "pred_label": int(score>=thr),
            "traj_variant": variant,
            "gate": float(g),
        })
        y_true.append(label); scores.append(float(score))

    # Save CSV
    sub_csv = os.path.join(out_dir, "subject_scores.csv")
    pd.DataFrame.from_records(records).to_csv(sub_csv, index=False)

    # Metrics @ global threshold (median of calibrated thresholds over subjects)
    thr_global = float(np.median([r["threshold"] for r in records])) if len(records)>0 else 0.0
    overall = compute_block(y_true, scores, thr_global)

    # Per-T-bin metrics
    per_bin = {}
    for b in ["T2","T3","T4p"]:
        idx = [i for i,r in enumerate(records) if ("T2" if r["n_scans"]==2 else ("T3" if r["n_scans"]==3 else "T4p"))==b]
        if not idx: per_bin[b]=None; continue
        yb = np.array(y_true)[idx]; sb = np.array(scores)[idx]
        per_bin[b] = compute_block(yb, sb, thr_global)

    metrics = {
        "Overall": overall,
        "PerTbin": per_bin,
        "Files": {"subject_scores_csv": sub_csv},
        "Notes": [
            "Scores are standardized using CN-train means/stds (persisted in state).",
            "Per-T-bin thresholds are CN-val quantiles (q or q_map in state).",
            "Gate bias for T>=4 applied if present in state.",
        ],
    }
    save_json(metrics, os.path.join(out_dir, "metrics.json"))

    # Print summary
    def fmt(v): return "nan" if v!=v else f"{v:.3f}"
    print("\n[SCORE] Summary @ global threshold")
    print(f" n={overall['n']} (AD={overall['n_AD']}, CN={overall['n_CN']})")
    print(f" AUROC={fmt(overall['AUROC'])} Acc={fmt(overall['Accuracy'])} BalAcc={fmt(overall['BalancedAccuracy'])} F1_AD={fmt(overall['F1_AD'])}")
    for b in ["T2","T3","T4p"]:
        blk=per_bin[b]
        if blk:
            print(f" [{b}] n={blk['n']} AUROC={fmt(blk['AUROC'])} Acc={fmt(blk['Accuracy'])} BalAcc={fmt(blk['BalancedAccuracy'])} F1_AD={fmt(blk['F1_AD'])}")
    print(f"[SCORE] Wrote: {sub_csv}")
    print("[SCORE] Done.")

if __name__ == "__main__":
    main()
