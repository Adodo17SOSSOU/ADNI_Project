# explain_subjects.py
# For each TEST subject, report which PCs contribute most to:
#  - residual component (age-conditional z^2 per PC, averaged over scans)
#  - trajectory component (block-wise contribution to Mahalanobis term)
#
# Writes: experiments/<run>/eval/subject_explanations.csv

import os, json
import numpy as np
import pandas as pd
import torch

from src.datasets import build_sequence_loader
from src.backbone_ae import AE3D, IN_SHAPE, Z_DIM, CHANNELS, DROPOUT_P
from src.longitudinal_model import LongitudinalCNModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EXPERIMENTS_ROOT = "experiments"
TEST_CSV = "data/metadata/test.csv"
TOPK = 5

def _find_latest_run(root: str) -> str:
    subs = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    subs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return subs[0]

def _encode_subject(ae, batch):
    ages = batch["ages"].numpy()
    diags = batch["diagnoses"]
    latents = []
    with torch.no_grad():
        for img in batch["images"]:
            x = img.unsqueeze(0).to(DEVICE)
            _, z = ae(x)
            latents.append(z.squeeze(0).cpu().numpy())
    return np.stack(latents,0), ages, np.array(diags, dtype=object)

def _subject_label(diagnoses):
    return int(np.any(diagnoses == "AD"))

def main():
    run_dir = _find_latest_run(EXPERIMENTS_ROOT)
    ckpt = os.path.join(run_dir, "checkpoints", "ae_best.pt")
    model_dir = os.path.join(run_dir, "model")
    out_csv = os.path.join(run_dir, "eval", "subject_explanations.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    # Load models
    ae = AE3D(in_channels=IN_SHAPE[0], z_dim=Z_DIM, channels=CHANNELS, dropout_p=DROPOUT_P).to(DEVICE)
    ae.load_state_dict(torch.load(ckpt, map_location=DEVICE)); ae.eval()
    ln = LongitudinalCNModel.load(model_dir)

    seq_loader = build_sequence_loader(TEST_CSV, load_images=True, shuffle=False)
    rows = []
    for batch in seq_loader:
        sid = batch["subject_id"]
        Z, ages, diags = _encode_subject(ae, batch)
        pcs = ln.pca.transform(Z)                 # [T,K]
        K = pcs.shape[1]
        # Residual PC-wise contributions (avg over scans)
        z = ln.age_model.zscores(pcs, ages)       # [T,K]
        res_pc = np.mean(z**2, axis=0)            # [K]
        top_res_idx = np.argsort(res_pc)[::-1][:TOPK]
        top_res = [(int(i), float(res_pc[i])) for i in top_res_idx]

        # Trajectory PC-wise contributions using diff * (Q diff) grouping
        # Build diff = [a0,b0,a1,b1,...] with ages centered
        a_c = ages.astype(np.float64) - ln.traj.age_center_
        diff_list = []
        for k in range(K):
            y = pcs[:, k].astype(np.float64)
            X = np.stack([np.ones_like(a_c), a_c], axis=1)
            beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            a_k, b_k = float(beta[0]), float(beta[1])
            diff_list.extend([a_k - ln.traj.mean_vec[2*k],
                              b_k - ln.traj.mean_vec[2*k+1]])
        diff = np.array(diff_list, dtype=np.float64)                 # [2K]
        Q = ln.traj.lw.precision_
        v = Q @ diff                                                # [2K]
        contrib_dim = diff * v                                      # per-dim contributions sum to md2
        traj_pc = np.array([contrib_dim[2*k] + contrib_dim[2*k+1] for k in range(K)])
        # use absolute magnitude for ranking
        top_traj_idx = np.argsort(np.abs(traj_pc))[::-1][:TOPK]
        top_traj = [(int(i), float(traj_pc[i])) for i in top_traj_idx]

        # Combine scores/pred
        r, t = ln._component_scores(pcs, ages, per_subject=True)
        r_z = (r - ln.res_scale_[0]) / ln.res_scale_[1]
        t_z = (t - ln.traj_scale_[0]) / ln.traj_scale_[1]
        combined = 0.6*t_z + 0.4*r_z  # adjust if you locked different weights
        thr = ln.calib.threshold(float(ages[-1])) if hasattr(ln.calib, "threshold") else np.inf
        pred = int(combined > thr)

        rows.append({
            "subject_id": sid,
            "label_true": _subject_label(diags),
            "pred_label": pred,
            "n_scans": int(len(ages)),
            "age_last": float(ages[-1]),
            "score": float(combined),
            "score_traj": float(t_z),
            "score_res": float(r_z),
            "top_residual_pcs": str(top_res),   # list of (pc_index, contribution)
            "top_trajectory_pcs": str(top_traj)
        })

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[EXPLAIN] Wrote {out_csv}")

if __name__ == "__main__":
    main()
