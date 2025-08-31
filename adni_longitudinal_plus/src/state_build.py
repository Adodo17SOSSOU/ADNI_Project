# -*- coding: utf-8 -*-
"""
Build, fit, persist, and load the MSC+LWGN+LDS state
with CN-train standardizers and per-T-bin calibrator.
Supports sweep params: h_age, h_lwgn, q_map, gate_bias_T4p.
"""
import os
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from .utils import save_pickle, load_pickle
from .normative_lwgn import (
    ZReduce, AgeOrthogonalizer, LWGNScorer,
    Z_DIM_RED, PCA_LDS_K
)
from .lds_traj import LDSTraj, GPBank

# ======== DEFAULTS ========
DEFAULT_Q = 0.90  # fallback quantile when q_map not provided
DEFAULT_H_AGE  = 5.0
DEFAULT_H_LWGN = 5.0
DEFAULT_GATE_BIAS_T4P = 0.0

@dataclass
class PersistedState:
    # Representation & transforms
    pca_red: PCA                  # z512 -> z256
    age_orth: AgeOrthogonalizer   # age trend grid on z256
    pca_lds: PCA                  # z256_ageorth -> K PCs (for LDS/GP)

    # Trajectory models
    lds: LDSTraj
    gp: GPBank

    # LWGN training bank (CN-train)
    lwgn_train_Z: np.ndarray      # [N,256] age-orth z for CN-train
    lwgn_train_A: np.ndarray      # [N] ages for CN-train

    # Standardization (CN-train subject-level)
    R_mean: float
    R_std: float
    T_mean: float
    T_std: float

    # Gate and calibrator
    gate: Any                     # LogisticRegression or stub
    thr_by_Tbin: Dict[str, float] # {"T2": thr, "T3": thr, "T4p": thr}
    quantile_q: float             # for reference

    # Sweep params saved for traceability
    h_age: float
    h_lwgn: float
    q_map: Dict[str, float]
    gate_bias_T4p: float

def _rows_to_subject_latents(rows, pca_red, age_orth, pca_lds):
    """Project rows -> per-subject ages, Z256o (age-orth), and PCs X for traj."""
    df = pd.DataFrame({
        "subject_id": [r["subject_id"] for r in rows],
        "age":        [float(r["age"]) for r in rows],
        "z":          [r["z"] for r in rows],
    })
    # z512 -> z256
    Z = pca_red.transform(np.stack(df["z"].to_list(), axis=0))
    # age-orth
    Z256o = np.stack([age_orth.remove_trend(z, a) for z, a in zip(Z, df["age"].values)], axis=0)
    # PCs for traj
    X = pca_lds.transform(Z256o)
    df = df.drop(columns=["z"])
    df["Z256o"] = list(Z256o)
    df["X"] = list(X)
    df = df.sort_values(["subject_id", "age"]).reset_index(drop=True)
    per_sub = []
    for sid, sub in df.groupby("subject_id"):
        ages = sub["age"].values.astype(np.float64)
        Zs = np.stack(sub["Z256o"].to_list(), axis=0).astype(np.float64)  # [T,256]
        Xs = np.stack(sub["X"].to_list(), axis=0).astype(np.float64)      # [T,K]
        per_sub.append((sid, ages, Zs, Xs))
    return per_sub

def build_and_fit(
    run_dir: str,
    cn_train_rows: List[Dict[str,Any]],
    cn_val_rows:   List[Dict[str,Any]],
    q: float = DEFAULT_Q,
    *,
    q_map: Optional[Dict[str, float]] = None,
    h_age: float = DEFAULT_H_AGE,
    h_lwgn: float = DEFAULT_H_LWGN,
    gate_bias_T4p: float = DEFAULT_GATE_BIAS_T4P,
) -> PersistedState:
    """
    Build full state. If q_map is provided, use per-T-bin quantiles; else use global q.
    h_age: bandwidth for age-orth grid; h_lwgn: bandwidth for LWGN residual density.
    gate_bias_T4p: add to gate p for T>=4 at inference (clipped to [0,1]).
    """
    # === PCA reduction to 256 on raw z ===
    Z_tr = np.stack([r["z"] for r in cn_train_rows], axis=0).astype(np.float32)
    A_tr = np.array([float(r["age"]) for r in cn_train_rows], np.float64)
    pca_red = PCA(n_components=Z_DIM_RED, random_state=42).fit(Z_tr)
    Z256_tr = pca_red.transform(Z_tr).astype(np.float32)

    # === Age-orthogonalization grid on Z256 ===
    age_orth = AgeOrthogonalizer(Z256_tr, A_tr).fit_grid(h=h_age)

    # transform CN-train with age removal
    Z256o_tr = np.stack([age_orth.remove_trend(z, a) for z, a in zip(Z256_tr, A_tr)], axis=0)

    # === PCA for LDS to K PCs (on age-orth) ===
    pca_lds = PCA(n_components=PCA_LDS_K, random_state=42).fit(Z256o_tr)

    # === Group by subject (CN-train) ===
    train_per_sub = _rows_to_subject_latents(cn_train_rows, pca_red, age_orth, pca_lds)

    # === LDS & GP ===
    ages_tr = [ages for _, ages, _, X in train_per_sub]
    X_tr    = [X     for _, ages, _, X in train_per_sub]
    lds = LDSTraj(PCA_LDS_K).fit(ages_tr, X_tr)
    gp  = GPBank(PCA_LDS_K); gp.fit(ages_tr, X_tr)

    # === LWGN scorer trained on CN-train bank ===
    lwgn_bank_Z = Z256o_tr.copy()
    lwgn_bank_A = A_tr.copy()
    lw = LWGNScorer(lwgn_bank_Z, lwgn_bank_A, h=h_lwgn)

    # === CN-train subject-level R and T (for standardization) ===
    R_train, T_train = [], []
    for _, ages, Zs, Xs in train_per_sub:
        R = lw.score_last(Zs[-1], float(ages[-1]))
        if len(ages) >= 4:
            Tscore = - lds.loglik_subject(ages, Xs)
        else:
            Tscore = - gp.loglik_subject(ages, Xs)
        R_train.append(float(R)); T_train.append(float(Tscore))
    R_train = np.array(R_train, np.float64)
    T_train = np.array(T_train, np.float64)
    R_mean, R_std = float(R_train.mean()), float(R_train.std() + 1e-8)
    T_mean, T_std = float(T_train.mean()), float(T_train.std() + 1e-8)

    # === Gate training on CN-val using standardized (Tstd, dt_med, age_last) ===
    val_per_sub = _rows_to_subject_latents(cn_val_rows, pca_red, age_orth, pca_lds)
    feats, targets = [], []
    for _, ages, Zs, Xs in val_per_sub:
        R = lw.score_last(Zs[-1], float(ages[-1]))
        if len(ages) >= 4:
            Tscore = - lds.loglik_subject(ages, Xs)
        else:
            Tscore = - gp.loglik_subject(ages, Xs)
        Tstd = (float(Tscore) - T_mean) / T_std
        Rstd = (float(R)      - R_mean) / R_std
        dt_med = float(np.median(np.diff(ages))) if len(ages) > 1 else 0.0
        feats.append([Tstd, dt_med, float(ages[-1])])
        targets.append(1 if Tstd <= Rstd else 0)
    feats = np.array(feats, np.float64) if len(feats) else np.zeros((0,3), np.float64)
    targets = np.array(targets, np.int32) if len(targets) else np.zeros((0,), np.int32)

    if feats.shape[0] >= 2 and len(np.unique(targets)) >= 2:
        gate = LogisticRegression(max_iter=1000).fit(feats, targets)
    else:
        class _Const:
            def predict_proba(self, X):
                import numpy as _np
                return _np.tile([0.5, 0.5], (len(X), 1))
        gate = _Const()

    # === Per-T-bin calibrator on CN-val (standardized fused scores) ===
    def Tbin(T: int) -> str: return "T2" if T == 2 else ("T3" if T == 3 else "T4p")
    fused_by_bin = {"T2": [], "T3": [], "T4p": []}
    for _, ages, Zs, Xs in val_per_sub:
        R = lw.score_last(Zs[-1], float(ages[-1]))
        if len(ages) >= 4:
            Tscore = - lds.loglik_subject(ages, Xs)
        else:
            Tscore = - gp.loglik_subject(ages, Xs)
        Tstd = (float(Tscore) - T_mean) / T_std
        Rstd = (float(R)      - R_mean) / R_std
        dt_med = float(np.median(np.diff(ages))) if len(ages) > 1 else 0.0
        Xg = np.array([[Tstd, dt_med, float(ages[-1])]], np.float64)
        if hasattr(gate, "predict_proba"):
            g = float(gate.predict_proba(Xg)[0, 1])
        else:
            g = 0.5
        # apply bias when T>=4 *at calibration time too*
        if len(ages) >= 4: g = float(np.clip(g + gate_bias_T4p, 0.0, 1.0))
        S = g * Tstd + (1.0 - g) * Rstd
        fused_by_bin[Tbin(len(ages))].append(float(S))

    # thresholds
    if q_map is None:
        q_map = {"T2": q, "T3": q, "T4p": q}
    thr_by_Tbin = {}
    for k, arr in fused_by_bin.items():
        if len(arr) == 0:
            thr_by_Tbin[k] = 0.0
        else:
            thr_by_Tbin[k] = float(np.quantile(np.asarray(arr, np.float64), q_map.get(k, q)))

    state = PersistedState(
        pca_red=pca_red,
        age_orth=age_orth,
        pca_lds=pca_lds,
        lds=lds,
        gp=gp,
        lwgn_train_Z=lwgn_bank_Z,
        lwgn_train_A=lwgn_bank_A,
        R_mean=R_mean, R_std=R_std,
        T_mean=T_mean, T_std=T_std,
        gate=gate,
        thr_by_Tbin=thr_by_Tbin,
        quantile_q=q,
        h_age=h_age,
        h_lwgn=h_lwgn,
        q_map=q_map,
        gate_bias_T4p=gate_bias_T4p,
    )
    save_pickle(state, os.path.join(run_dir, "msc_state.pkl"))
    return state

def load_state(run_dir: str) -> PersistedState:
    return load_pickle(os.path.join(run_dir, "msc_state.pkl"))
