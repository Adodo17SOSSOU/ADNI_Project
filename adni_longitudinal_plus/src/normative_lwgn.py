# -*- coding: utf-8 -*-
"""
Age-orthogonalization (local weighted quadratic) + Locally Weighted Gaussian with shrinkage.
PCA reduction to 256 for stability; LDS uses K=64 PCs.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any
import numpy as np
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from .utils import gaussian_kernel_1d

# ======== CONSTANTS ========
Z_DIM_RAW = 512     # from MSC encoder
Z_DIM_RED = 256     # PCA on CN
PCA_LDS_K = 64      # PCs for LDS / GP
AGE_GRID_MIN = 45.0
AGE_GRID_MAX = 95.0
AGE_GRID_STEP = 0.5
KERNEL_H = 5.0
SUBSET_MAX = 1024   # max samples per local neighborhood for covariance

def poly_design(a: np.ndarray):
    a = np.asarray(a, np.float64).reshape(-1)
    return np.stack([np.ones_like(a), a, a*a], axis=1)

@dataclass
class AgeOrthGrid:
    ages_grid: np.ndarray          # [G,]
    coefs: np.ndarray              # [G, Zred, 3]
    def predict(self, a: float) -> np.ndarray:
        # linear interpolate coefs in age
        a = float(a)
        g = self.ages_grid
        idx = np.clip(np.searchsorted(g, a) - 1, 0, len(g)-2)
        t = 0.0 if g[idx+1]==g[idx] else (a - g[idx])/(g[idx+1]-g[idx])
        return (1-t)*self.coefs[idx] + t*self.coefs[idx+1]  # [Zred,3]

class AgeOrthogonalizer:
    def __init__(self, z_red: np.ndarray, ages: np.ndarray):
        self.z_red = np.asarray(z_red, np.float64)  # [N,Zred]
        self.ages  = np.asarray(ages,  np.float64)  # [N,]
        self.grid = None
    def fit_grid(self, ages_grid=None, h=KERNEL_H):
        if ages_grid is None:
            ages_grid = np.arange(AGE_GRID_MIN, AGE_GRID_MAX+1e-6, AGE_GRID_STEP, dtype=np.float64)
        N, D = self.z_red.shape
        G = len(ages_grid)
        coefs = np.zeros((G, D, 3), np.float64)
        Xall = poly_design(self.ages)  # [N,3]
        for gi,a0 in enumerate(ages_grid):
            w = gaussian_kernel_1d(self.ages, a0, h)
            # weighted least squares: (X^T W X)^{-1} X^T W y (per-dim)
            W = w[:,None]
            XtWX = Xall.T @ (W * Xall) + 1e-6*np.eye(3)
            XtW = Xall.T @ (W * self.z_red)
            B = np.linalg.solve(XtWX, XtW)  # [3,D]
            coefs[gi] = B.T
        self.grid = AgeOrthGrid(ages_grid, coefs)
        return self

    def remove_trend(self, z_red: np.ndarray, age: float) -> np.ndarray:
        B = self.grid.predict(age)  # [D,3]
        mu = poly_design(np.array([age])) @ B.T  # [1,D]
        return (np.asarray(z_red, np.float64).reshape(1,-1) - mu).reshape(-1)  # [D,]

class LWGNScorer:
    """
    Locally Weighted Gaussian Neighborhood: Mahalanobis energy using locally weighted mean
    and Ledoit-Wolf shrinkage covariance on a resampled neighborhood.
    """
    def __init__(self, z_red_train: np.ndarray, ages_train: np.ndarray, h=KERNEL_H):
        self.Z = np.asarray(z_red_train, np.float64)
        self.A = np.asarray(ages_train,  np.float64)
        self.h = h

    def _local_subset(self, a0: float):
        w = gaussian_kernel_1d(self.A, a0, self.h)
        # pick top weights
        idx = np.argsort(-w)
        idx = idx[:min(SUBSET_MAX, len(idx))]
        return idx, w[idx] / (w[idx].sum() + 1e-12)

    def score_last(self, z_red_last: np.ndarray, age_last: float) -> float:
        idx, w = self._local_subset(age_last)
        Zs = self.Z[idx]  # [M,D]
        # weighted mean
        mu = (w[:,None] * Zs).sum(axis=0)
        # center & resample proportional to weights to emulate weighted covariance
        M = len(idx)
        m_rep = min(max(256, 4*z_red_last.size), 2048)
        rng = np.random.RandomState(123)
        J = rng.choice(M, size=min(m_rep, M), replace=False, p=w/w.sum())
        Xc = Zs[J] - mu
        lw = LedoitWolf().fit(Xc)
        C = lw.covariance_ + 1e-4*np.eye(Xc.shape[1])
        delta = (z_red_last - mu)
        try:
            vinv = np.linalg.solve(C, delta)
        except np.linalg.LinAlgError:
            vinv = np.linalg.pinv(C) @ delta
        return float(delta @ vinv)

@dataclass
class ZReduce:
    pca_red: PCA       # to 256
    pca_lds: PCA       # to 64 (fit on age-orth z_red)
