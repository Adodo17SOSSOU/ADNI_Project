# -*- coding: utf-8 -*-
"""
Promote one of the saved grid-search combos into the active state.
- Reads eval/sweeps/grid_results.csv (80 combos you already have).
- Selects best row using a simple strategy (or explicit ROW_ID).
- Rebuilds msc_state.pkl with that combo's hyperparams.
- Prints a short summary.

Run:
  export PYTHONPATH=.
  python -u -m adni_longitudinal_plus.src.promote_from_grid
"""
import os
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any

from .utils import load_pickle
from .state_build import build_and_fit

# ========= EDIT THESE CONSTANTS =========
GRID_CSV = "eval/sweeps/grid_results.csv"
RUN_DIR  = None   # e.g., "experiments/run_20250824_210044"; None -> latest
ROW_ID: Optional[int] = None  # set to an integer to force-pick that row; else uses SELECTION_METHOD
TOP_K_PREVIEW = 10

# Selection method: "balacc_then_auroc" | "weighted"
SELECTION_METHOD = "balacc_then_auroc"

# For "weighted": composite = sum(weight * metric)
WEIGHTS = {
    "BalAcc": 0.6,
    "AUROC":  0.4,
    # (optional) per-bin nudges:
    "BalAcc_T2": 0.05,
    "BalAcc_T3": 0.05,
    "BalAcc_T4p": 0.05,
}

# Optional filters (set to None to disable)
MIN_AUROC_OVERALL = 0.75
MIN_AUROC_T2      = 0.70
MIN_AUROC_T3      = 0.70
MIN_AUROC_T4P     = 0.70
# =======================================

def latest_run_dir():
    exps = [d for d in os.listdir("experiments") if d.startswith("run_")]
    if not exps:
        raise FileNotFoundError("No experiments/run_* found. Run fit first.")
    exps.sort()
    return os.path.join("experiments", exps[-1])

def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    m = pd.Series([True]*len(df))
    if MIN_AUROC_OVERALL is not None:
        m &= df["AUROC"].fillna(-np.inf) >= MIN_AUROC_OVERALL
    if "AUROC_T2" in df.columns and MIN_AUROC_T2 is not None:
        m &= df["AUROC_T2"].fillna(-np.inf) >= MIN_AUROC_T2
    if "AUROC_T3" in df.columns and MIN_AUROC_T3 is not None:
        m &= df["AUROC_T3"].fillna(-np.inf) >= MIN_AUROC_T3
    if "AUROC_T4p" in df.columns and MIN_AUROC_T4P is not None:
        m &= df["AUROC_T4p"].fillna(-np.inf) >= MIN_AUROC_T4P
    return df[m].copy()

def rank_df(df: pd.DataFrame) -> pd.DataFrame:
    if SELECTION_METHOD == "balacc_then_auroc":
        return df.sort_values(["BalAcc","AUROC"], ascending=False)
    elif SELECTION_METHOD == "weighted":
        score = np.zeros(len(df), dtype=np.float64)
        for k,w in WEIGHTS.items():
            if k in df.columns and np.isfinite(w):
                score += w * df[k].fillna(df[k].mean()).to_numpy()
        df = df.copy()
        df["_score"] = score
        return df.sort_values(["_score"], ascending=False)
    else:
        raise ValueError(f"Unknown SELECTION_METHOD: {SELECTION_METHOD}")

def promote_row(row: pd.Series, run_dir: str):
    # Extract hyperparams
    h_age   = float(row["h_age"])
    h_lwgn  = float(row["h_lwgn"])
    q_map   = {"T2": float(row["q_T2"]), "T3": float(row["q_T3"]), "T4p": float(row["q_T4p"])}
    gbias   = float(row["gate_bias_T4p"])
    # Load latents
    lt_train = os.path.join(run_dir, "latents_train.pkl")
    lt_val   = os.path.join(run_dir, "latents_val.pkl")
    if not (os.path.exists(lt_train) and os.path.exists(lt_val)):
        raise FileNotFoundError(f"Missing latents:\n  {lt_train}\n  {lt_val}")
    cn_train_rows = load_pickle(lt_train)
    cn_val_rows   = load_pickle(lt_val)
    # Rebuild and persist state with chosen hyperparams
    state = build_and_fit(
        run_dir, cn_train_rows, cn_val_rows,
        q=max(q_map.values()), q_map=q_map,
        h_age=h_age, h_lwgn=h_lwgn, gate_bias_T4p=gbias
    )
    print("[PROMOTE] Saved:", os.path.join(run_dir, "msc_state.pkl"))
    print("[PROMOTE] thr_by_Tbin:", state.thr_by_Tbin)
    print("[PROMOTE] h_age=%.2f  h_lwgn=%.2f  q_map=%s  gate_bias_T4p=%.2f"
          % (h_age, h_lwgn, q_map, gbias))

def main():
    run_dir = RUN_DIR or latest_run_dir()
    if not os.path.exists(GRID_CSV):
        raise FileNotFoundError(f"Grid CSV not found: {GRID_CSV}")
    df = pd.read_csv(GRID_CSV)
    if df.shape[0] == 0:
        raise RuntimeError("Grid CSV has no rows.")
    # Basic sanitization
    needed = ["h_age","h_lwgn","q_T2","q_T3","q_T4p","gate_bias_T4p","AUROC","BalAcc"]
    for c in needed:
        if c not in df.columns:
            raise RuntimeError(f"Missing column in grid CSV: {c}")
    # Filter + rank
    dff = apply_filters(df)
    if dff.shape[0] == 0:
        print("[PROMOTE] Filters removed all rows; relaxing filters and proceeding with full grid.")
        dff = df.copy()
    if ROW_ID is not None:
        if ROW_ID < 0 or ROW_ID >= dff.shape[0]:
            raise IndexError(f"ROW_ID {ROW_ID} out of range 0..{dff.shape[0]-1}")
        chosen = dff.iloc[ROW_ID]
        print(f"[PROMOTE] Using ROW_ID={ROW_ID}")
    else:
        ranked = rank_df(dff)
        print(f"[PROMOTE] Top {min(TOP_K_PREVIEW, len(ranked))} candidates:")
        print(ranked.head(TOP_K_PREVIEW).to_string(index=True))
        chosen = ranked.iloc[0]
        print("[PROMOTE] Auto-selected the first row above.")
    # Promote
    promote_row(chosen, run_dir)
    print("[PROMOTE] Done. Now rescore:")
    print("  export PYTHONPATH=.")
    print("  python -u -m adni_longitudinal_plus.src.score")

if __name__ == "__main__":
    main()
