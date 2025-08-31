# -*- coding: utf-8 -*-
"""
Rebuild the MSC+LWGN+LDS state (msc_state.pkl) from saved latents.
- Uses CN-train/val latents: latents_train.pkl, latents_val.pkl
- Writes: experiments/<run>/msc_state.pkl
Set RUN_DIR if you want a specific run; else it picks the latest.
"""

import os
from .utils import load_pickle
from .state_build import build_and_fit

# ======== CONSTANTS (edit here) ========
RUN_DIR = None  # e.g., "experiments/run_20250824_210044"; None -> latest

def latest_run_dir():
    exps = [d for d in os.listdir("experiments") if d.startswith("run_")]
    if not exps:
        raise FileNotFoundError("No experiments/run_* found. Run fit first.")
    exps.sort()
    return os.path.join("experiments", exps[-1])

def main():
    run_dir = RUN_DIR or latest_run_dir()
    lt_train = os.path.join(run_dir, "latents_train.pkl")
    lt_val   = os.path.join(run_dir, "latents_val.pkl")
    if not (os.path.exists(lt_train) and os.path.exists(lt_val)):
        raise FileNotFoundError(
            f"Missing latents. Expected:\n  {lt_train}\n  {lt_val}\nRun fit.py to generate them."
        )
    print(f"[REBUILD] Run dir: {run_dir}")
    print("[REBUILD] Loading latents...")
    cn_train_rows = load_pickle(lt_train)
    cn_val_rows   = load_pickle(lt_val)
    print("[REBUILD] Building state (PCA256 + AgeOrth + PCA64 + LDS + GP + Gate + Calibrator)...")
    state = build_and_fit(run_dir, cn_train_rows, cn_val_rows, q=0.90)
    print("[REBUILD] Done.")
    # Small summary
    print(f"[REBUILD] Thresholds by T-bin: {state.thr_by_Tbin}")
    print(f"[REBUILD] R_mean={state.R_mean:.4f} R_std={state.R_std:.4f} | "
          f"T_mean={state.T_mean:.4f} T_std={state.T_std:.4f}")

if __name__ == "__main__":
    main()
