# -*- coding: utf-8 -*-
import os, json, pickle, math, random, datetime as dt
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, f1_score

# ======== CONSTANTS ========
SEED: int = 2025
RUNS_DIR: str = "experiments"
EVAL_DIR: str = "eval"
OS_MAKEDIRS_EXIST_OK = True

def set_seed(seed: int = SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def now_stamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")

def make_run_dir() -> str:
    run_dir = os.path.join(RUNS_DIR, f"run_{now_stamp()}")
    os.makedirs(run_dir, exist_ok=OS_MAKEDIRS_EXIST_OK)
    return run_dir

def save_pickle(obj, path: str):
    with open(path, "wb") as f: pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

def load_pickle(path: str):
    with open(path, "rb") as f: return pickle.load(f)

def save_json(obj, path: str):
    with open(path, "w") as f: json.dump(obj, f, indent=2)

def cosine_warmup_lambda(global_step: int, warmup_steps: int, total_steps: int) -> float:
    if global_step < warmup_steps:
        return float(global_step + 1) / float(max(1, warmup_steps))
    progress = float(global_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.5 * (1.0 + math.cos(math.pi * progress))

def gaussian_kernel_1d(x: np.ndarray, x0: float, h: float) -> np.ndarray:
    x = np.asarray(x, np.float64).reshape(-1)
    return np.exp(-0.5 * ((x - x0) / max(1e-6, h)) ** 2)

def subject_groups(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    return {sid: sub.sort_values("age").reset_index(drop=True) for sid, sub in df.groupby("subject_id")}

def compute_basic_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float):
    y_true = np.asarray(y_true, int); scores = np.asarray(scores, float)
    y_pred = (scores >= threshold).astype(int)
    out = {
        "AUROC": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true))==2 else float("nan"),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "BalancedAccuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "F1_AD": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "Sensitivity_AD": float(np.sum((y_true==1)&(y_pred==1)) / max(1, np.sum(y_true==1))),
        "Specificity_CN": float(np.sum((y_true==0)&(y_pred==0)) / max(1, np.sum(y_true==0))),
        "Threshold": float(threshold),
    }
    return out
