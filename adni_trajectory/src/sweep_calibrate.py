# sweep_calibrate.py
# Grid over (W_TRAJ, W_RES, quantile), calibrate on CN-val, eval on test.
# No retraining. Uses your latest run. Supports 3-group length-aware calibration (T==2, T==3, T>=4)
# and HBTS (Bayesian trajectory) for short series.

import os
import numpy as np, pandas as pd, torch
from itertools import product

from src.datasets import build_sequence_loader
from src.backbone_ae import AE3D, IN_SHAPE, Z_DIM, CHANNELS, DROPOUT_P
from src.longitudinal_model import (
    LongitudinalCNModel,
    CalibratorAgeQuantile, CalibratorLenAgeQuantileT,
    AGE_BINS, CALIB_SPLIT_BY_T
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EXPERIMENTS_ROOT = "experiments"
VAL_CSV  = "data/metadata/val.csv"   # CN only
TEST_CSV = "data/metadata/test.csv"  # CN + AD

# ---- You can edit these two to try T>=2 / T>=3 / T>=4 / T>=5 per split ----
MIN_SCANS_TRAINVAL = 3    # min scans kept on VAL (for calibration)
MIN_SCANS_TEST     = 3    # min scans kept on TEST (for evaluation)

# Grid (includes trajectory-only)
GRID_W = [(0.5,0.5), (0.6,0.4), (0.7,0.3), (0.8,0.2), (0.9,0.1), (1.0,0.0)]
GRID_Q = [0.70, 0.75, 0.80, 0.90, 0.95]

def _find_latest_run(root: str) -> str:
    subs = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    if not subs:
        raise FileNotFoundError(f"No runs found in {root}")
    subs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return subs[0]

def _encode_subjects(ae, loader):
    ae.eval()
    out = {}
    with torch.no_grad():
        for b in loader:
            sid, ages, diags = b["subject_id"], b["ages"].numpy(), b["diagnoses"]
            latents = []
            for img in b["images"]:
                x = img.unsqueeze(0).to(DEVICE)
                _, z = ae(x)
                latents.append(z.squeeze(0).cpu().numpy())
            out[sid] = {"latents": np.stack(latents, 0),
                        "ages": ages,
                        "diagnoses": np.array(diags, dtype=object)}
    return out

def _subject_label(diagnoses):  # AD if any AD scan
    return int(np.any(diagnoses == "AD"))

def _components_for_subject(ln: LongitudinalCNModel, latents: np.ndarray, ages: np.ndarray):
    """
    Returns:
      r_z  : standardized residual component
      t_z  : standardized trajectory component (HBTS if T<=3, WLS if T>=4)
      a_last: last age
      T    : number of scans
    """
    pcs = ln.pca.transform(latents)
    # residual + WLS trajectory (raw)
    r_raw, t_wls_raw = ln._component_scores(pcs, ages, per_subject=True)
    # HBTS trajectory (raw)
    t_bayes_raw = ln.traj_bayes.marginal_nll(pcs, ages, ln.age_model)

    # standardize with training scales saved in ln
    r_z  = (r_raw      - ln.res_scale_[0])        / ln.res_scale_[1]
    tw_z = (t_wls_raw  - ln.traj_scale_[0])       / ln.traj_scale_[1]
    tb_z = (t_bayes_raw- ln.traj_bayes_scale_[0]) / ln.traj_bayes_scale_[1]

    T = int(len(ages))
    t_z = tb_z if T <= 3 else tw_z
    return r_z, t_z, float(ages[-1]), T

def _metrics(y_true, y_score, y_pred):
    from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, confusion_matrix
    try:
        auroc = float(roc_auc_score(y_true, y_score))
    except Exception:
        auroc = float("nan")
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return dict(auroc=auroc, accuracy=acc, balanced_accuracy=bacc,
                sensitivity_AD=sens, specificity_CN=spec,
                tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))

def main():
    run_dir = _find_latest_run(EXPERIMENTS_ROOT)
    ckpt = os.path.join(run_dir, "checkpoints", "ae_best.pt")
    model_dir = os.path.join(run_dir, "model")
    out_dir = os.path.join(run_dir, "sweeps")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[SWEEP] Using run: {run_dir}")
    print(f"[SWEEP] VAL min scans = {MIN_SCANS_TRAINVAL} | TEST min scans = {MIN_SCANS_TEST}")

    # Load AE + CN model
    ae = AE3D(in_channels=IN_SHAPE[0], z_dim=Z_DIM, channels=CHANNELS, dropout_p=DROPOUT_P).to(DEVICE)
    ae.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    ln = LongitudinalCNModel.load(model_dir)

    # Encode VAL & TEST once (no min-scan filter in loader; we filter after encoding)
    val_subjects  = _encode_subjects(ae, build_sequence_loader(VAL_CSV,  load_images=True))
    test_subjects = _encode_subjects(ae, build_sequence_loader(TEST_CSV, load_images=True))

    # Precompute components for all subjects
    def prep(subs):
        rows = []
        for sid, d in subs.items():
            r_z, t_z, age_last, T = _components_for_subject(ln, d["latents"], d["ages"])
            rows.append(dict(subject_id=sid, r_z=r_z, t_z=t_z, age_last=age_last,
                             n_scans=T, y=_subject_label(d["diagnoses"])))
        return pd.DataFrame(rows)

    df_val_all  = prep(val_subjects)
    df_test_all = prep(test_subjects)

    # Apply min-scan filters per split
    df_val  = df_val_all [df_val_all ["n_scans"] >= MIN_SCANS_TRAINVAL].reset_index(drop=True)
    df_test = df_test_all[df_test_all["n_scans"] >= MIN_SCANS_TEST    ].reset_index(drop=True)

    if len(df_val) == 0:
        raise RuntimeError(f"No VAL subjects after filtering with MIN_SCANS_TRAINVAL={MIN_SCANS_TRAINVAL}")
    if len(df_test) == 0:
        raise RuntimeError(f"No TEST subjects after filtering with MIN_SCANS_TEST={MIN_SCANS_TEST}")

    print(f"[SWEEP] Encoded VAL subjects: {len(df_val)} | TEST subjects: {len(df_test)}")

    results = []
    for (wt, wr), q in product(GRID_W, GRID_Q):
        # combine components
        sv = wt * df_val["t_z"].values + wr * df_val["r_z"].values
        st = wt * df_test["t_z"].values + wr * df_test["r_z"].values

        # age(+length)-conditional calibration on VAL
        if CALIB_SPLIT_BY_T:
            calib = CalibratorLenAgeQuantileT(n_bins=AGE_BINS, quantile=q)\
                    .fit(sv, df_val["age_last"].values, df_val["n_scans"].values.astype(int))
            thr_test = np.array([calib.threshold(a, n) for a, n in
                                 zip(df_test["age_last"].values, df_test["n_scans"].values.astype(int))])
        else:
            calib = CalibratorAgeQuantile(n_bins=AGE_BINS, quantile=q)\
                    .fit(sv, df_val["age_last"].values)
            thr_test = np.array([calib.threshold(a) for a in df_test["age_last"].values])

        y_true = df_test["y"].values.astype(int)
        y_pred = (st > thr_test).astype(int)

        m = _metrics(y_true, st, y_pred)
        m.update(dict(W_TRAJ=wt, W_RES=wr, quantile=q))
        results.append(m)

    df_res = pd.DataFrame(results).sort_values(["balanced_accuracy", "auroc"], ascending=[False, False])
    out_csv = os.path.join(out_dir, "sweep_results.csv")
    df_res.to_csv(out_csv, index=False)

    print(df_res.head(12).to_string(index=False))
    print(f"[SWEEP] Wrote: {out_csv}")

if __name__ == "__main__":
    main()
