# longitudinal_model.py
# CN-only longitudinal model:
#  - PCA on latents
#  - Age-conditional normals per PC (mean/variance via polynomial regression)
#  - Two trajectory scorers:
#       * WLS plug-in Gaussian on (intercept, slope) with Ledoit-Wolf covariance (good for T>=4)
#       * Hierarchical Bayesian Trajectory Scoring (HBTS): integrates (alpha,beta) under a CN prior
#         with heteroscedastic scan noise (great for T=2–3)
#  - Adaptive combination with residual component + age- (and length-) aware calibration
#
# Dependencies: numpy, pandas, torch, scikit-learn

import os
import math
import json
import pickle
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple

from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.covariance import LedoitWolf

# Backward-compat alias so pickled objects referencing "longitudinal_model.*" load fine
import sys as _sys
_sys.modules.setdefault("longitudinal_model", _sys.modules[__name__])

# -----------------------
# CONSTANTS (edit here)
# -----------------------
PCA_DIM = 48                      # K components used downstream
POLY_DEG_MEAN = 2                 # polynomial degree for mean(age)
POLY_DEG_VAR  = 2                 # polynomial degree for var(age) fit on squared residuals
VAR_FLOOR = 1e-4                  # minimum variance per PC to avoid divide-by-zero

# Weights (used when adaptive schedule is disabled)
W_TRAJ = 1                     # default trajectory weight
W_RES  = 0                      # default residual weight

AGE_BINS = 4                      # number of bins for age-conditional calibration
CALIB_QUANTILE = 0.90             # CN-val quantile for thresholding (tune with recalibrate_quantile.py)

# Longitudinal minimum scans for fitting priors (set to 2 or 3 as desired)
MIN_SUBJECT_SCANS = 5             # <-- set to 2 if you want min=2 globally

# Options
CONF_RESIDUALIZE = False          # optional linear residualization (e.g., site/scanner), on PCs
CALIB_SPLIT_BY_T = True           # use length-aware calibration (T=2, T=3, T>=4)
USE_ADAPTIVE_WEIGHTS = True       # adapt W_TRAJ by sequence length & age span

# Span-aware cutoffs (years) for shaving trajectory weight when visits are very close
SPAN_SHAVE_1 = 0.8
SPAN_SHAVE_2 = 0.4
TRAJ_SHAVE_1 = 0.1
TRAJ_SHAVE_2 = 0.2
TRAJ_MIN_W   = 0.2

# -----------------------
# Helpers
# -----------------------

def _poly_design(x: np.ndarray, deg: int) -> np.ndarray:
    pf = PolynomialFeatures(degree=deg, include_bias=True)
    return pf.fit_transform(x.reshape(-1, 1))

def _fit_poly(y: np.ndarray, x: np.ndarray, deg: int) -> Tuple[np.ndarray, float]:
    X = _poly_design(x, deg)
    lr = LinearRegression()
    lr.fit(X, y)
    return lr.coef_, float(lr.intercept_)

def _predict_poly(coef: np.ndarray, intercept: float, x: np.ndarray, deg: int) -> np.ndarray:
    X = _poly_design(x, deg)
    return X @ coef.reshape(-1,) + intercept

def _center_age(a: np.ndarray) -> Tuple[np.ndarray, float]:
    mu = float(np.mean(a))
    return a - mu, mu

def _mahalanobis_nll(x: np.ndarray, mean: np.ndarray, lw: LedoitWolf) -> float:
    d = x.shape[0]
    diff = x - mean
    Q = lw.precision_
    logdet = np.linalg.slogdet(lw.covariance_)[1]
    md2 = float(diff.T @ Q @ diff)
    nll = 0.5 * (md2 + logdet + d * math.log(2 * math.pi))
    return nll

def _safe_var(v: np.ndarray) -> np.ndarray:
    return np.maximum(v, VAR_FLOOR)

def _standardize(v: np.ndarray) -> Tuple[np.ndarray, float, float]:
    m = float(np.mean(v))
    s = float(np.std(v) + 1e-8)
    return (v - m) / s, m, s

def _linear_fit(y: np.ndarray, x: np.ndarray) -> Tuple[float, float]:
    # OLS: y ~ a + b*x
    X = np.stack([np.ones_like(x), x], axis=1)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    a, b = float(beta[0]), float(beta[1])
    return a, b

def _wls_linear_fit(y: np.ndarray, x: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
    """
    Weighted LS: y ~ a + b x with diagonal weights w (larger w = more trust)
    """
    X = np.stack([np.ones_like(x), x], axis=1)
    w_clip = np.clip(w, 1e-8, None).astype(np.float64)
    Xw = X * w_clip[:, None]
    yw = y * w_clip
    beta, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
    a, b = float(beta[0]), float(beta[1])
    return a, b

# Optional confound residualization hook (nice-to-have)
def linear_residualize(latents: np.ndarray, design: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Regress out design (e.g., one-hot site/scanner) from each latent dim using CN-train only.
    latents: [N, K]
    design: [N, P]
    Returns residualized latents and dict with beta for reuse.
    """
    X = np.column_stack([np.ones((design.shape[0], 1)), design])  # add intercept
    XtX_inv = np.linalg.pinv(X.T @ X)
    betas = []
    R = []
    for k in range(latents.shape[1]):
        y = latents[:, k:k+1]
        beta = XtX_inv @ X.T @ y
        yhat = X @ beta
        r = y - yhat
        betas.append(beta.squeeze())
        R.append(r.squeeze())
    R = np.stack(R, axis=1)
    info = {"beta": np.stack(betas, axis=0), "p": design.shape[1]}
    return R, info

def linear_residualize_apply(latents: np.ndarray, design: np.ndarray, info: Dict) -> np.ndarray:
    X = np.column_stack([np.ones((design.shape[0], 1)), design])
    beta = info["beta"]  # [K, P+1]
    yhat = X @ beta.T
    return latents - yhat

# -----------------------
# Core components
# -----------------------

@dataclass
class AgeConditionalNormal:
    coef_mean: np.ndarray      # [K, deg+1]
    intercept_mean: np.ndarray # [K]
    coef_var: np.ndarray       # [K, deg+1]
    intercept_var: np.ndarray  # [K]
    deg_mean: int = POLY_DEG_MEAN
    deg_var: int = POLY_DEG_VAR

    def predict_mean(self, age: np.ndarray) -> np.ndarray:
        X = _poly_design(age, self.deg_mean)
        return X @ self.coef_mean.T + self.intercept_mean

    def predict_var(self, age: np.ndarray) -> np.ndarray:
        X = _poly_design(age, self.deg_var)
        v = X @ self.coef_var.T + self.intercept_var
        return _safe_var(v)

    def zscores(self, pcs: np.ndarray, age: np.ndarray) -> np.ndarray:
        m = self.predict_mean(age)
        v = self.predict_var(age)
        return (pcs - m) / np.sqrt(v)

    def nll_per_scan(self, pcs: np.ndarray, age: np.ndarray) -> np.ndarray:
        m = self.predict_mean(age)
        v = self.predict_var(age)
        return 0.5 * (np.sum(((pcs - m) ** 2) / v + np.log(v), axis=1) + pcs.shape[1] * math.log(2 * math.pi))

class TrajectoryCN:
    """
    Distribution of per-subject (intercept, slope) concatenated over K PCs.
    Ages are centered by global mean age from CN-train for stability.
    If age_model is provided, uses WLS with weights w_tk = 1 / Var_k(age_t).
    """
    def __init__(self, age_model: "AgeConditionalNormal" = None):
        self.mean_vec: np.ndarray = None     # [2K]
        self.lw: LedoitWolf = None
        self.K: int = None
        self.age_center_: float = 0.0
        self.age_model = age_model

    def _fit_ab_matrix(self, pcs: np.ndarray, ages: np.ndarray) -> np.ndarray:
        a_c = ages.astype(np.float64) - self.age_center_
        K = pcs.shape[1]
        ab = []
        if self.age_model is None:
            for k in range(K):
                y = pcs[:, k].astype(np.float64)
                a_k, b_k = _linear_fit(y, a_c)
                ab.extend([a_k, b_k])
        else:
            var = self.age_model.predict_var(ages.astype(np.float64))  # [T,K]
            for k in range(K):
                y = pcs[:, k].astype(np.float64)
                w = 1.0 / np.maximum(var[:, k], 1e-6)
                a_k, b_k = _wls_linear_fit(y, a_c, w)
                ab.extend([a_k, b_k])
        return np.array(ab, dtype=np.float64)

    def fit(self, subject_pcs: Dict[str, Dict[str, np.ndarray]]):
        ages_all = []
        for _, d in subject_pcs.items():
            if d["pcs"].shape[0] >= MIN_SUBJECT_SCANS:
                ages_all.append(d["ages"].astype(np.float64))
        if not ages_all:
            raise ValueError("No subjects with enough scans to fit TrajectoryCN.")
        all_ages = np.concatenate(ages_all, axis=0)
        _, mu_age = _center_age(all_ages)
        self.age_center_ = mu_age

        mats = []
        for _, d in subject_pcs.items():
            pcs = d["pcs"].astype(np.float64)
            ages = d["ages"].astype(np.float64)
            if pcs.shape[0] < MIN_SUBJECT_SCANS:
                continue
            mats.append(self._fit_ab_matrix(pcs, ages))
        V = np.stack(mats, axis=0)  # [N, 2K]
        self.K = V.shape[1] // 2
        self.mean_vec = np.mean(V, axis=0)
        self.lw = LedoitWolf().fit(V)
        return self

    def nll(self, pcs: np.ndarray, ages: np.ndarray) -> float:
        v = self._fit_ab_matrix(pcs, ages)
        return _mahalanobis_nll(v, self.mean_vec, self.lw)

# --- HBTS: Bayesian integrated trajectory scorer (great for T=2–3) ------------

class BayesianTrajectoryCN:
    """
    Hierarchical Bayesian trajectory prior per PC:
      For each PC k, (alpha_k, beta_k) ~ N(m_k, S_k) learned from CN-train subjects (via WLS fits).
      Subject marginal likelihood uses heteroscedastic scan noise from the age model:
        y_k | a ~ N(H m_k,  Σ_k + H S_k H^T),  H=[1, a_c],  Σ_k=diag(σ_k^2(age))
      Score = sum_k -log p(y_k | a).
    """
    def __init__(self):
        self.m = None       # [K, 2]
        self.S = None       # [K, 2, 2]
        self.K = None
        self.age_center_ = 0.0

    @staticmethod
    def _wls_ab(y, a_c, var):
        w = 1.0 / np.maximum(var, 1e-6)
        X = np.stack([np.ones_like(a_c), a_c], axis=1)  # [T,2]
        Xw = X * w[:, None]
        XtX = Xw.T @ X
        Xty = Xw.T @ y
        try:
            beta = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            beta = np.linalg.pinv(XtX) @ Xty
        return float(beta[0]), float(beta[1])

    def fit(self, subject_pcs: Dict[str, Dict[str, np.ndarray]], age_model: AgeConditionalNormal):
        # Global age center (match TrajectoryCN)
        ages_all = []
        for _, d in subject_pcs.items():
            ages_all.append(d["ages"].astype(np.float64))
        all_ages = np.concatenate(ages_all, axis=0)
        self.age_center_ = float(np.mean(all_ages))

        # Determine K
        any_sid = next(iter(subject_pcs))
        self.K = int(subject_pcs[any_sid]["pcs"].shape[1])

        AB = [[] for _ in range(self.K)]
        for _, d in subject_pcs.items():
            pcs = d["pcs"].astype(np.float64)
            ages = d["ages"].astype(np.float64)
            a_c = ages - self.age_center_
            var_all = age_model.predict_var(ages)  # [T,K]
            for k in range(self.K):
                y = pcs[:, k]
                a_k, b_k = self._wls_ab(y, a_c, var_all[:, k])
                AB[k].append([a_k, b_k])

        m = np.zeros((self.K, 2), dtype=np.float64)
        S = np.zeros((self.K, 2, 2), dtype=np.float64)
        for k in range(self.K):
            V = np.array(AB[k], dtype=np.float64)  # [N_subj, 2]
            m[k] = np.mean(V, axis=0)
            lw = LedoitWolf().fit(V)
            S[k] = lw.covariance_
        self.m, self.S = m, S
        return self

    def marginal_nll(self, pcs: np.ndarray, ages: np.ndarray, age_model: AgeConditionalNormal) -> float:
        ages = ages.astype(np.float64)
        a_c = ages - self.age_center_
        T = pcs.shape[0]
        H = np.stack([np.ones_like(a_c), a_c], axis=1)  # [T,2]
        nll = 0.0
        for k in range(self.K):
            y = pcs[:, k].astype(np.float64)
            m_k = self.m[k]        # [2]
            S_k = self.S[k]        # [2,2]
            var_k = age_model.predict_var(ages)[:, k]    # [T]
            Sigma = np.diag(np.maximum(var_k, 1e-6))     # [T,T]
            C = Sigma + H @ S_k @ H.T                    # [T,T]
            diff = y - H @ m_k
            try:
                L = np.linalg.cholesky(C + 1e-8*np.eye(T))
                sol = np.linalg.solve(L.T, np.linalg.solve(L, diff))
                logdet = 2.0 * np.sum(np.log(np.diag(L)))
            except np.linalg.LinAlgError:
                Ci = np.linalg.pinv(C)
                sol = Ci @ diff
                sign, logdet = np.linalg.slogdet(C + 1e-8*np.eye(T))
            md2 = float(diff.T @ sol)
            nll += 0.5 * (md2 + logdet + T * math.log(2 * math.pi))
        return float(nll)

# -----------------------
# Calibrators
# -----------------------

class CalibratorAgeQuantile:
    """Age-conditional thresholding: split ages into bins, store the CN-val quantile per bin."""
    def __init__(self, n_bins=AGE_BINS, quantile=CALIB_QUANTILE):
        self.n_bins = n_bins
        self.quantile = quantile
        self.bin_edges: np.ndarray = None
        self.thr_per_bin: np.ndarray = None
        self.global_thr: float = None

    def fit(self, scores: np.ndarray, ages_last: np.ndarray):
        assert scores.shape == ages_last.shape
        self.bin_edges = np.quantile(ages_last, np.linspace(0, 1, self.n_bins + 1))
        self.bin_edges = np.unique(self.bin_edges)
        if self.bin_edges.size < 3:
            self.bin_edges = np.linspace(ages_last.min(), ages_last.max(), num=3)
        thr = []
        for b in range(self.bin_edges.size - 1):
            lo, hi = self.bin_edges[b], self.bin_edges[b + 1]
            mask = (ages_last >= lo) & (ages_last <= hi if b == self.bin_edges.size - 2 else ages_last < hi)
            if np.sum(mask) < 5:
                thr.append(np.quantile(scores, self.quantile))
            else:
                thr.append(np.quantile(scores[mask], self.quantile))
        self.thr_per_bin = np.array(thr, dtype=np.float32)
        self.global_thr = float(np.quantile(scores, self.quantile))
        return self

    def threshold(self, age_last: float) -> float:
        idx = np.searchsorted(self.bin_edges[1:-1], age_last, side="right")
        idx = min(max(idx, 0), self.thr_per_bin.size - 1)
        return float(self.thr_per_bin[idx])

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({
                "bin_edges": self.bin_edges,
                "thr_per_bin": self.thr_per_bin,
                "global_thr": self.global_thr,
                "n_bins": self.n_bins,
                "quantile": self.quantile,
            }, f)

    @staticmethod
    def load(path: str):
        with open(path, "rb") as f:
            d = pickle.load(f)
        obj = CalibratorAgeQuantile(n_bins=d["n_bins"], quantile=d["quantile"])
        obj.bin_edges = d["bin_edges"]
        obj.thr_per_bin = d["thr_per_bin"]
        obj.global_thr = d["global_thr"]
        return obj

class CalibratorLenAgeQuantileT:
    """
    Length+age calibration with 3 groups: T==2, T==3, T>=4.
    Falls back to global q if a bin is sparse.
    """
    def __init__(self, n_bins=AGE_BINS, quantile=CALIB_QUANTILE):
        self.n_bins = n_bins
        self.quantile = quantile
        self.bin_edges = None
        self.thr_T2 = None
        self.thr_T3 = None
        self.thr_T4p = None
        self.global_thr = None

    def fit(self, scores: np.ndarray, ages_last: np.ndarray, n_scans: np.ndarray):
        assert scores.shape == ages_last.shape == n_scans.shape
        self.bin_edges = np.quantile(ages_last, np.linspace(0, 1, self.n_bins + 1))
        self.bin_edges = np.unique(self.bin_edges)
        if self.bin_edges.size < 3:
            self.bin_edges = np.linspace(ages_last.min(), ages_last.max(), num=3)

        def per_group(mask_group):
            thr = []
            for b in range(self.bin_edges.size - 1):
                lo, hi = self.bin_edges[b], self.bin_edges[b + 1]
                in_age = (ages_last >= lo) & (ages_last <= hi if b == self.bin_edges.size - 2 else ages_last < hi)
                mask = in_age & mask_group
                if np.sum(mask) < 5:
                    thr.append(np.quantile(scores, self.quantile))
                else:
                    thr.append(np.quantile(scores[mask], self.quantile))
            return np.array(thr, dtype=np.float32)

        self.thr_T2  = per_group(n_scans == 2)
        self.thr_T3  = per_group(n_scans == 3)
        self.thr_T4p = per_group(n_scans >= 4)
        self.global_thr = float(np.quantile(scores, self.quantile))
        return self

    def threshold(self, age_last: float, n_scans: int) -> float:
        edges = self.bin_edges
        idx = np.searchsorted(edges[1:-1], age_last, side="right")
        idx = int(min(max(idx, 0), len(edges) - 2))
        if n_scans == 2:
            thr_vec = self.thr_T2
        elif n_scans == 3:
            thr_vec = self.thr_T3
        else:
            thr_vec = self.thr_T4p
        return float(thr_vec[idx])

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({
                "bin_edges": self.bin_edges,
                "thr_T2": self.thr_T2,
                "thr_T3": self.thr_T3,
                "thr_T4p": self.thr_T4p,
                "global_thr": self.global_thr,
                "n_bins": self.n_bins,
                "quantile": self.quantile,
            }, f)

    @staticmethod
    def load(path: str):
        with open(path, "rb") as f:
            d = pickle.load(f)
        obj = CalibratorLenAgeQuantileT(n_bins=d["n_bins"], quantile=d["quantile"])
        obj.bin_edges = d["bin_edges"]
        obj.thr_T2  = d["thr_T2"]
        obj.thr_T3  = d["thr_T3"]
        obj.thr_T4p = d["thr_T4p"]
        obj.global_thr = d["global_thr"]
        return obj

# -----------------------
# Orchestrator
# -----------------------

def _traj_weight_for_T_span(T: int, ages: np.ndarray) -> float:
    # base weight by length
    base = 0.4 if T <= 2 else (0.6 if T == 3 else 1.0)
    if ages is None or len(ages) < 2:
        return base
    span = float(ages[-1] - ages[0])
    if span < SPAN_SHAVE_2:
        base = max(TRAJ_MIN_W, base - TRAJ_SHAVE_2)
    elif span < SPAN_SHAVE_1:
        base = max(TRAJ_MIN_W, base - TRAJ_SHAVE_1)
    return base

class LongitudinalCNModel:
    """
    Fit:
      - PCA on CN-train latents
      - Age-conditional normals on CN-train PCs
      - TrajectoryCN (WLS) on CN-train (per-subject PC trajectories)
      - BayesianTrajectoryCN (HBTS) prior per PC from CN-train
      - Standardize residual, WLS-trajectory, and HBTS-trajectory components using CN-train subjects
      - Calibrator using CN-val subjects: τ(age_last[, T])
    Score:
      - For T<=3: use HBTS trajectory; for T>=4: use WLS trajectory
      - Combined score = w_T(T, span) * z_traj  + (1 - w_T) * z_res
      - Predict AD if score > τ(age_last[, T])
    """
    def __init__(self):
        self.pca = PCA(n_components=PCA_DIM, svd_solver="auto", random_state=42)
        self.age_model: AgeConditionalNormal = None
        self.traj: TrajectoryCN = None                 # WLS plug-in
        self.traj_bayes: BayesianTrajectoryCN = None   # HBTS
        self.res_scale_: Tuple[float, float] = (0.0, 1.0)
        self.traj_scale_: Tuple[float, float] = (0.0, 1.0)
        self.traj_bayes_scale_: Tuple[float, float] = (0.0, 1.0)
        self.calib = None
        self.conf_info_: Dict = None
        self.use_adaptive_weights: bool = USE_ADAPTIVE_WEIGHTS

    # ----- fitting -----

    def fit_pca(self, Z_cn_train: np.ndarray):
        self.pca.fit(Z_cn_train)
        return self

    def _fit_age_model(self, pcs_cn: np.ndarray, ages_cn: np.ndarray):
        K = pcs_cn.shape[1]
        coef_m, int_m, coef_v, int_v = [], [], [], []
        for k in range(K):
            y = pcs_cn[:, k]
            c_m, i_m = _fit_poly(y, ages_cn, POLY_DEG_MEAN)
            mu = _predict_poly(c_m, i_m, ages_cn, POLY_DEG_MEAN)
            res2 = (y - mu) ** 2
            c_v, i_v = _fit_poly(res2, ages_cn, POLY_DEG_VAR)
            coef_m.append(c_m); int_m.append(i_m)
            coef_v.append(c_v); int_v.append(i_v)
        self.age_model = AgeConditionalNormal(
            coef_mean=np.stack(coef_m, axis=0),
            intercept_mean=np.array(int_m),
            coef_var=np.stack(coef_v, axis=0),
            intercept_var=np.array(int_v),
            deg_mean=POLY_DEG_MEAN,
            deg_var=POLY_DEG_VAR,
        )
        return self

    def _component_scores(self, pcs: np.ndarray, ages: np.ndarray, per_subject=False) -> Tuple[float, float]:
        z = self.age_model.zscores(pcs, ages)                 # [T,K]
        chi = np.sum(z ** 2, axis=1)                          # [T]
        res_comp = float(np.mean(chi))
        traj_comp = self.traj.nll(pcs, ages) if per_subject else np.nan
        return res_comp, traj_comp

    def _standardize_components(self, res_vals: np.ndarray, traj_vals: np.ndarray):
        res_z, m_r, s_r = _standardize(res_vals)
        tr_z, m_t, s_t = _standardize(traj_vals)
        self.res_scale_ = (m_r, s_r)
        self.traj_scale_ = (m_t, s_t)
        return res_z, tr_z

    def fit(self,
            cn_train_subjects: Dict[str, Dict[str, np.ndarray]],
            cn_val_subjects: Dict[str, Dict[str, np.ndarray]],
            design_cn_train: np.ndarray = None,
            design_cn_val: np.ndarray = None):
        # Flatten CN-train scans
        Z_list, A_list = [], []
        subj_pcs_train = {}
        for sid, d in cn_train_subjects.items():
            Z_list.append(d["latents"])
            A_list.append(d["ages"])
        Z_cn = np.concatenate(Z_list, axis=0)
        ages_cn = np.concatenate(A_list, axis=0).astype(np.float64)

        # PCA on CN-train latents
        self.fit_pca(Z_cn)
        pcs_all = self.pca.transform(Z_cn)

        # Optional residualization on PCs
        if CONF_RESIDUALIZE and design_cn_train is not None:
            pcs_all, self.conf_info_ = linear_residualize(pcs_all, design_cn_train)

        # Build subject PCs for trajectory fits
        idx = 0
        for sid, d in cn_train_subjects.items():
            T = d["latents"].shape[0]
            pcs = pcs_all[idx:idx+T]
            subj_pcs_train[sid] = {"pcs": pcs, "ages": d["ages"].astype(np.float64)}
            idx += T

        # Fit age model + trajectory priors
        self._fit_age_model(pcs_all, ages_cn)
        self.traj = TrajectoryCN(age_model=self.age_model).fit(subj_pcs_train)
        self.traj_bayes = BayesianTrajectoryCN().fit(subj_pcs_train, self.age_model)

        # Component standardization using CN-train subjects
        res_vals, traj_wls_vals, traj_bayes_vals = [], [], []
        for _, d in subj_pcs_train.items():
            r, t_wls = self._component_scores(d["pcs"], d["ages"], per_subject=True)
            res_vals.append(r)
            traj_wls_vals.append(t_wls)
            t_bayes = self.traj_bayes.marginal_nll(d["pcs"], d["ages"], self.age_model)
            traj_bayes_vals.append(t_bayes)
        res_vals = np.array(res_vals, dtype=np.float64)
        traj_wls_vals = np.array(traj_wls_vals, dtype=np.float64)
        traj_bayes_vals = np.array(traj_bayes_vals, dtype=np.float64)

        # Standardize all three
        res_z, m_r, s_r = _standardize(res_vals);              self.res_scale_ = (m_r, s_r)
        trw_z, m_tw, s_tw = _standardize(traj_wls_vals);       self.traj_scale_ = (m_tw, s_tw)
        trb_z, m_tb, s_tb = _standardize(traj_bayes_vals);     self.traj_bayes_scale_ = (m_tb, s_tb)

        # Calibrator on CN-val subjects (adaptive combining)
        scores_val, ages_last, n_last = [], [], []
        for _, d in cn_val_subjects.items():
            pcs = self.pca.transform(d["latents"])
            if CONF_RESIDUALIZE and design_cn_val is not None and self.conf_info_ is not None:
                pcs = linear_residualize_apply(pcs, design_cn_val, self.conf_info_)
            r, t_wls = self._component_scores(pcs, d["ages"], per_subject=True)
            t_bayes = self.traj_bayes.marginal_nll(pcs, d["ages"], self.age_model)
            r_z  = (r       - self.res_scale_[0])        / self.res_scale_[1]
            tw_z = (t_wls   - self.traj_scale_[0])       / self.traj_scale_[1]
            tb_z = (t_bayes - self.traj_bayes_scale_[0]) / self.traj_bayes_scale_[1]
            Tlen = int(len(d["ages"]))
            wT = _traj_weight_for_T_span(Tlen, d["ages"]) if self.use_adaptive_weights else W_TRAJ
            t_z = tb_z if Tlen <= 3 else tw_z
            score = wT * t_z + (1.0 - wT) * r_z
            scores_val.append(score)
            ages_last.append(float(d["ages"][-1]))
            n_last.append(Tlen)
        scores_val = np.array(scores_val, dtype=np.float64)
        ages_last = np.array(ages_last, dtype=np.float64)
        n_last = np.array(n_last, dtype=np.int32)

        if CALIB_SPLIT_BY_T:
            self.calib = CalibratorLenAgeQuantileT(n_bins=AGE_BINS, quantile=CALIB_QUANTILE)\
                         .fit(scores_val, ages_last, n_last)
        else:
            self.calib = CalibratorAgeQuantile(n_bins=AGE_BINS, quantile=CALIB_QUANTILE)\
                         .fit(scores_val, ages_last)
        return self

    # ----- scoring -----

    def score_subject(self, latents: np.ndarray, ages: np.ndarray) -> Dict:
        pcs = self.pca.transform(latents)
        r, t_wls = self._component_scores(pcs, ages, per_subject=True)
        t_bayes = self.traj_bayes.marginal_nll(pcs, ages, self.age_model)

        r_z  = (r       - self.res_scale_[0])        / self.res_scale_[1]
        tw_z = (t_wls   - self.traj_scale_[0])       / self.traj_scale_[1]
        tb_z = (t_bayes - self.traj_bayes_scale_[0]) / self.traj_bayes_scale_[1]

        Tlen = int(len(ages))
        wT = _traj_weight_for_T_span(Tlen, ages) if self.use_adaptive_weights else W_TRAJ
        t_z = tb_z if Tlen <= 3 else tw_z
        combined = wT * t_z + (1.0 - wT) * r_z

        age_last = float(ages[-1])
        if hasattr(self.calib, "thr_T2"):  # length-aware calibrator
            thr = self.calib.threshold(age_last, Tlen)
        else:
            thr = self.calib.threshold(age_last)
        pred = int(combined > thr)
        return {
            "score": float(combined),
            "score_traj": float(t_z),
            "score_res": float(r_z),
            "threshold": float(thr),
            "age_last": age_last,
            "n_scans": Tlen,
            "pred_label": int(pred),
        }

    # ----- persistence -----

    def save(self, folder: str):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "pca.pkl"), "wb") as f:
            pickle.dump(self.pca, f)
        with open(os.path.join(folder, "age_model.pkl"), "wb") as f:
            pickle.dump(self.age_model, f)

        # WLS trajectory params
        with open(os.path.join(folder, "traj.pkl"), "wb") as f:
            pickle.dump({
                "mean_vec": self.traj.mean_vec,
                "covariance_": self.traj.lw.covariance_,
                "precision_": self.traj.lw.precision_,
                "age_center_": self.traj.age_center_,
                "K": self.traj.K,
            }, f)

        # HBTS prior params
        with open(os.path.join(folder, "traj_bayes.pkl"), "wb") as f:
            pickle.dump({
                "m": self.traj_bayes.m,          # [K,2]
                "S": self.traj_bayes.S,          # [K,2,2]
                "age_center_": self.traj_bayes.age_center_,
                "K": self.traj_bayes.K,
            }, f)

        with open(os.path.join(folder, "scales.json"), "w") as f:
            json.dump({
                "res_scale": self.res_scale_,
                "traj_scale": self.traj_scale_,
                "traj_bayes_scale": self.traj_bayes_scale_,
                "weights": {"traj_base": W_TRAJ, "res_base": W_RES, "adaptive": bool(self.use_adaptive_weights)},
                "pca_dim": PCA_DIM,
                "poly_deg": {"mean": POLY_DEG_MEAN, "var": POLY_DEG_VAR},
                "calibration": {
                    "type": "len_age_T" if CALIB_SPLIT_BY_T else "age_only",
                    "quantile": float(CALIB_QUANTILE),
                    "age_bins": int(AGE_BINS),
                },
                "min_subject_scans": int(MIN_SUBJECT_SCANS)
            }, f, indent=2)

        # Calibrator object
        if self.calib is not None:
            self.calib.save(os.path.join(folder, "calibrator.pkl"))

        if self.conf_info_ is not None:
            with open(os.path.join(folder, "confound.pkl"), "wb") as f:
                pickle.dump(self.conf_info_, f)

    @staticmethod
    def load(folder: str):
        obj = LongitudinalCNModel()
        with open(os.path.join(folder, "pca.pkl"), "rb") as f:
            obj.pca = pickle.load(f)
        with open(os.path.join(folder, "age_model.pkl"), "rb") as f:
            obj.age_model = pickle.load(f)

        # WLS trajectory
        with open(os.path.join(folder, "traj.pkl"), "rb") as f:
            d = pickle.load(f)
        tr = TrajectoryCN()
        tr.mean_vec = d["mean_vec"]
        tr.lw = LedoitWolf().fit(np.random.randn(10, d["mean_vec"].shape[0]))  # dummy init
        tr.lw.covariance_ = d["covariance_"]
        tr.lw.precision_  = d["precision_"]
        tr.age_center_ = d["age_center_"]
        tr.K = d["K"]
        obj.traj = tr

        # HBTS trajectory
        bayes_p = os.path.join(folder, "traj_bayes.pkl")
        if os.path.exists(bayes_p):
            with open(bayes_p, "rb") as f:
                bd = pickle.load(f)
            tb = BayesianTrajectoryCN()
            tb.m = bd["m"]; tb.S = bd["S"]; tb.age_center_ = bd["age_center_"]; tb.K = bd["K"]
            obj.traj_bayes = tb
        else:
            # Backward compat: if absent, create a degenerate HBTS that mirrors WLS (will be suboptimal for T<=3)
            tb = BayesianTrajectoryCN()
            tb.m = np.zeros((tr.K, 2), dtype=np.float64)
            tb.S = np.stack([np.eye(2) for _ in range(tr.K)], axis=0)
            tb.age_center_ = tr.age_center_
            tb.K = tr.K
            obj.traj_bayes = tb

        # Scales + weights + calib meta
        scales_p = os.path.join(folder, "scales.json")
        if os.path.exists(scales_p):
            with open(scales_p, "r") as f:
                sc = json.load(f)
            obj.res_scale_ = tuple(sc.get("res_scale", (0.0, 1.0)))
            obj.traj_scale_ = tuple(sc.get("traj_scale", (0.0, 1.0)))
            obj.traj_bayes_scale_ = tuple(sc.get("traj_bayes_scale", (0.0, 1.0)))
            meta_w = sc.get("weights", {})
            obj.use_adaptive_weights = bool(meta_w.get("adaptive", True))

        calib_path = os.path.join(folder, "calibrator.pkl")
        if os.path.exists(calib_path):
            with open(calib_path, "rb") as f:
                dcal = pickle.load(f)
            # route to appropriate calibrator class
            if isinstance(dcal, dict):
                if "thr_T2" in dcal and "thr_T3" in dcal:
                    obj.calib = CalibratorLenAgeQuantileT.load(calib_path)
                elif "thr_T4" in dcal or "thr_T5p" in dcal:
                    # compat with earlier 2-group version
                    obj.calib = CalibratorAgeQuantile.load(calib_path)  # fallback: behave like age-only
                else:
                    obj.calib = CalibratorAgeQuantile.load(calib_path)
            else:
                obj.calib = CalibratorAgeQuantile.load(calib_path)

        conf_p = os.path.join(folder, "confound.pkl")
        if os.path.exists(conf_p):
            with open(conf_p, "rb") as f:
                obj.conf_info_ = pickle.load(f)
        return obj
