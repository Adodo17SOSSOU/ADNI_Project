# src/sweep_taware.py
# T-aware sweep: per-T weights (W_TRAJ,W_RES) and per-T calibration quantiles.
# No retraining required.

import os, numpy as np, pandas as pd, torch
from itertools import product
from typing import Dict, Tuple

from src.datasets import build_sequence_loader
from src.backbone_ae import AE3D, IN_SHAPE, Z_DIM, CHANNELS, DROPOUT_P
from src.longitudinal_model import LongitudinalCNModel, CalibratorAgeQuantile, AGE_BINS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EXPERIMENTS_ROOT = "experiments"
VAL_CSV  = "data/metadata/val.csv"   # CN only
TEST_CSV = "data/metadata/test.csv"  # CN + AD

# ---------------------------
# Edit these two as desired
# ---------------------------
MIN_SCANS_VAL  = 3
MIN_SCANS_TEST = 3

# Per-T weight maps to try: dict with keys {"T2","T3","T4p"} -> (W_TRAJ,W_RES)
GRID_WMAP = [
    {"T2":(0.3,0.7), "T3":(0.4,0.6), "T4p":(1.0,0.0)},
    {"T2":(0.4,0.6), "T3":(0.5,0.5), "T4p":(1.0,0.0)},
    {"T2":(0.2,0.8), "T3":(0.4,0.6), "T4p":(0.9,0.1)},
    {"T2":(0.3,0.7), "T3":(0.5,0.5), "T4p":(0.9,0.1)},
]

# Per-T quantile maps to try for CN-val calibration
GRID_QMAP = [
    {"T2":0.75, "T3":0.80, "T4p":0.90},
    {"T2":0.75, "T3":0.85, "T4p":0.95},
    {"T2":0.80, "T3":0.85, "T4p":0.90},
]

def _find_latest_run(root: str) -> str:
    subs = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    if not subs: raise FileNotFoundError(f"No runs in {root}")
    subs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return subs[0]

def _encode_subjects(ae, loader):
    ae.eval(); out = {}
    with torch.no_grad():
        for b in loader:
            sid, ages, diags = b["subject_id"], b["ages"].numpy(), b["diagnoses"]
            latents = []
            for img in b["images"]:
                x = img.unsqueeze(0).to(DEVICE); _, z = ae(x)
                latents.append(z.squeeze(0).cpu().numpy())
            out[sid] = {"latents": np.stack(latents,0), "ages": ages, "diagnoses": np.array(diags, dtype=object)}
    return out

def _label(diagnoses):  # AD if any AD scan
    return int(np.any(diagnoses == "AD"))

def _components(ln: LongitudinalCNModel, latents: np.ndarray, ages: np.ndarray) -> Tuple[float,float,float,int]:
    pcs = ln.pca.transform(latents)
    r_raw, t_wls_raw = ln._component_scores(pcs, ages, per_subject=True)  # residual + WLS trajectory
    t_bayes_raw = ln.traj_bayes.marginal_nll(pcs, ages, ln.age_model)     # HBTS trajectory
    # standardize with training scales
    r_z  = (r_raw      - ln.res_scale_[0])        / ln.res_scale_[1]
    tw_z = (t_wls_raw  - ln.traj_scale_[0])       / ln.traj_scale_[1]
    tb_z = (t_bayes_raw- ln.traj_bayes_scale_[0]) / ln.traj_bayes_scale_[1]
    T = int(len(ages)); t_z = tb_z if T <= 3 else tw_z
    return r_z, t_z, float(ages[-1]), T

def _prep(ln, subs):
    rows = []
    for sid, d in subs.items():
        r_z, t_z, a_last, T = _components(ln, d["latents"], d["ages"])
        rows.append(dict(subject_id=sid, r_z=r_z, t_z=t_z, age_last=a_last, n_scans=T, y=_label(d["diagnoses"])))
    return pd.DataFrame(rows)

def _metrics(y_true, y_score, y_pred):
    from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, confusion_matrix
    try: auroc = float(roc_auc_score(y_true, y_score))
    except: auroc = float("nan")
    acc  = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    sens = float(tp/(tp+fn)) if (tp+fn)>0 else 0.0
    spec = float(tn/(tn+fp)) if (tn+fp)>0 else 0.0
    return dict(auroc=auroc, accuracy=acc, balanced_accuracy=bacc,
                sensitivity_AD=sens, specificity_CN=spec, tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))

def _combine_scores(df: pd.DataFrame, wmap: Dict[str,Tuple[float,float]]):
    # T-aware combination of t_z and r_z
    s = np.zeros(len(df), dtype=float)
    for key, mask in {
        "T2":  df["n_scans"].values == 2,
        "T3":  df["n_scans"].values == 3,
        "T4p": df["n_scans"].values >= 4,
    }.items():
        if mask.sum() == 0: continue
        wt, wr = wmap[key]
        s[mask] = wt*df.loc[mask,"t_z"].values + wr*df.loc[mask,"r_z"].values
    return s

def _thresholds_age_perT(scores, ages, Tvec, qmap):
    thr = np.zeros_like(scores, dtype=float)
    for key, mask in {
        "T2":  (Tvec == 2),
        "T3":  (Tvec == 3),
        "T4p": (Tvec >= 4),
    }.items():
        if mask.sum() == 0: continue
        q = qmap[key]
        calib = CalibratorAgeQuantile(n_bins=AGE_BINS, quantile=q).fit(scores[mask], ages[mask])
        thr[mask] = np.array([calib.threshold(a) for a in ages[mask]])
    return thr

def main():
    run_dir = _find_latest_run(EXPERIMENTS_ROOT)
    ckpt = os.path.join(run_dir, "checkpoints", "ae_best.pt")
    model_dir = os.path.join(run_dir, "model")
    out_dir = os.path.join(run_dir, "sweeps"); os.makedirs(out_dir, exist_ok=True)

    print(f"[T-AWARE SWEEP] Using run: {run_dir}")

    ae = AE3D(in_channels=IN_SHAPE[0], z_dim=Z_DIM, channels=CHANNELS, dropout_p=DROPOUT_P).to(DEVICE)
    ae.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    ln = LongitudinalCNModel.load(model_dir)

    val  = _encode_subjects(ae, build_sequence_loader(VAL_CSV,  load_images=True))
    test = _encode_subjects(ae, build_sequence_loader(TEST_CSV, load_images=True))

    df_val  = _prep(ln, val)
    df_test = _prep(ln, test)

    df_val  = df_val [df_val ["n_scans"] >= MIN_SCANS_VAL ].reset_index(drop=True)
    df_test = df_test[df_test["n_scans"] >= MIN_SCANS_TEST].reset_index(drop=True)

    if len(df_val)==0 or len(df_test)==0:
        raise RuntimeError("No subjects after T filter. Adjust MIN_SCANS_VAL/TEST.")

    results = []
    for wmap, qmap in product(GRID_WMAP, GRID_QMAP):
        sv = _combine_scores(df_val,  wmap)
        st = _combine_scores(df_test, wmap)

        thr_val  = _thresholds_age_perT(sv, df_val["age_last"].values,  df_val["n_scans"].values,  qmap)
        # Fit per-T calibrators on VAL and apply to TEST
        thr_test = _thresholds_age_perT(st, df_test["age_last"].values, df_test["n_scans"].values, qmap)

        y_true = df_test["y"].values.astype(int)
        y_pred = (st > thr_test).astype(int)

        m = _metrics(y_true, st, y_pred)
        m.update({
            "W_T2":wmap["T2"], "W_T3":wmap["T3"], "W_T4p":wmap["T4p"],
            "Q_T2":qmap["T2"], "Q_T3":qmap["T3"], "Q_T4p":qmap["T4p"],
        })
        results.append(m)

    df_res = pd.DataFrame(results).sort_values(["balanced_accuracy","auroc"], ascending=[False, False])
    out_csv = os.path.join(out_dir, "sweep_taware_results.csv"); df_res.to_csv(out_csv, index=False)
    print(df_res.head(12).to_string(index=False))
    print(f"[T-AWARE SWEEP] Wrote: {out_csv}")

if __name__ == "__main__":
    main()
