# -*- coding: utf-8 -*-
"""
AR(1) continuous-time LDS on PCs with GP fallback for short T.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel

# ======== CONSTANTS ========
LAMBDA_GRID = np.linspace(0.00, 0.50, 51)  # per year
EPS = 1e-6

@dataclass
class LDSParams:
    lambdas: np.ndarray  # [K,] decay (per year)
    sigmas: np.ndarray   # [K,] process noise std

class LDSTraj:
    def __init__(self, K: int):
        self.K = K
        self.params: LDSParams|None = None

    def fit(self, ages_all: List[np.ndarray], X_all: List[np.ndarray]):
        """
        ages_all: list of [T] arrays (CN subjects)
        X_all:    list of [T,K] arrays (age-orth PCs)
        """
        K = self.K
        # collect pairs
        pairs = [[] for _ in range(K)]  # each: list of (x_{t-1}, x_t, dt)
        for ages, X in zip(ages_all, X_all):
            ages = np.asarray(ages, np.float64)
            X = np.asarray(X, np.float64)  # [T,K]
            for t in range(1, len(ages)):
                dt = max(1e-3, float(ages[t]-ages[t-1]))
                for k in range(K):
                    pairs[k].append((X[t-1,k], X[t,k], dt))
        lambdas = np.zeros(K, np.float64)
        sigmas  = np.zeros(K, np.float64)
        for k in range(K):
            P = np.array(pairs[k], dtype=np.float64)
            if P.shape[0] < 8:
                lambdas[k]=0.1; sigmas[k]=np.std(P[:,1]-P[:,0]) if P.shape[0]>1 else 1.0
                continue
            x0, x1, dt = P[:,0], P[:,1], P[:,2]
            best_L = 0.1; best_sse = 1e99; best_sigma=1.0
            for L in LAMBDA_GRID:
                rho = np.exp(-L*dt)
                resid = x1 - rho*x0
                sse = float(np.mean(resid**2))
                if sse < best_sse:
                    best_sse = sse; best_L=L; best_sigma = float(np.std(resid)+EPS)
            lambdas[k]=best_L; sigmas[k]=max(EPS, best_sigma)
        self.params = LDSParams(lambdas, sigmas)
        return self

    def loglik_subject(self, ages: np.ndarray, X: np.ndarray) -> float:
        """
        ages: [T]
        X:    [T,K] age-orth PCs
        """
        ages = np.asarray(ages, np.float64); X=np.asarray(X, np.float64)
        K = self.K; T = len(ages)
        lam = self.params.lambdas; sig = self.params.sigmas
        ll = 0.0
        for k in range(K):
            # assume prior N(0, sig^2/(2*lam)) at t0 (OU stationary), with guard for lam~0
            s0 = (sig[k]**2)/(2*max(EPS, lam[k]))
            xprev = X[0,k]
            ll += -0.5*(np.log(2*np.pi*s0)+ (xprev**2)/max(EPS,s0))
            for t in range(1,T):
                dt = max(1e-3, float(ages[t]-ages[t-1]))
                rho = np.exp(-lam[k]*dt)
                mean = rho * xprev
                var  = (sig[k]**2) * (1 - np.exp(-2*lam[k]*dt)) / (2*max(EPS,lam[k]))
                resid = X[t,k] - mean
                ll += -0.5*(np.log(2*np.pi*max(EPS,var)) + (resid**2)/max(EPS,var))
                xprev = X[t,k]
        return float(ll)

class GPBank:
    """GP fallback on PCs for short T."""
    def __init__(self, K: int):
        self.K = K
        self.kernels = [ConstantKernel(1.0)*RBF(length_scale=5.0)+WhiteKernel(noise_level=1e-3) for _ in range(K)]
        self.models: List[Any] = [None]*K
    def fit(self, ages_all: List[np.ndarray], X_all: List[np.ndarray]):
        # pool across CN into (age, value) per PC
        ages_cat = np.concatenate([a for a in ages_all], axis=0).astype(np.float64)
        for k in range(self.K):
            vals = np.concatenate([X[:,k] for X in X_all], axis=0).astype(np.float64)
            gpr = GaussianProcessRegressor(kernel=self.kernels[k], alpha=0.0, normalize_y=False, n_restarts_optimizer=1, random_state=42)
            gpr.fit(ages_cat[:,None], vals)
            self.models[k] = gpr
    def loglik_subject(self, ages: np.ndarray, X: np.ndarray) -> float:
        ages = np.asarray(ages, np.float64); T=len(ages)
        ll=0.0
        for k in range(self.K):
            Kmm = self.models[k].kernel_(ages[:,None], ages[:,None]) + 1e-6*np.eye(T)
            y   = X[:,k].astype(np.float64)
            L = np.linalg.cholesky(Kmm)
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
            logdet = 2.0*np.sum(np.log(np.diag(L)))
            ll += -0.5*(y@alpha + logdet + T*np.log(2*np.pi))
        return float(ll)
