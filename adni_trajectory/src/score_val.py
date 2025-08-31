# score_val.py
# Scores the CN-only VAL set and writes subject_scores.csv under the latest run's eval_val/.

import os
import numpy as np
import pandas as pd
import torch

from src.datasets import set_seed, build_sequence_loader, MIN_SCANS_TRAINVAL
from src.backbone_ae import AE3D, IN_SHAPE, Z_DIM, CHANNELS, DROPOUT_P
from src.longitudinal_model import LongitudinalCNModel

RANDOM_SEED = 42
EXPERIMENTS_ROOT = "experiments"
VAL_CSV = "data/metadata/val.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def _find_latest_run(root: str) -> str:
    subs = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    if not subs:
        raise FileNotFoundError(f"No runs found in {root}")
    subs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return subs[0]

def _encode_subjects(model, loader):
    model.eval()
    out = {}
    with torch.no_grad():
        for batch in loader:
            sid = batch["subject_id"]
            ages = batch["ages"].numpy()
            latents = []
            for img in batch["images"]:
                x = img.unsqueeze(0).to(DEVICE)
                _, z = model(x)
                latents.append(z.squeeze(0).cpu().numpy())
            out[sid] = {"latents": np.stack(latents, 0), "ages": ages}
    return out

def main():
    set_seed(RANDOM_SEED)
    run_dir = _find_latest_run(EXPERIMENTS_ROOT)
    ckpt = os.path.join(run_dir, "checkpoints", "ae_best.pt")
    model_dir = os.path.join(run_dir, "model")
    out_dir = os.path.join(run_dir, "eval_val")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[VAL] Using run: {run_dir}")
    print(f"[VAL] Enforcing MIN_SCANS_TRAINVAL={MIN_SCANS_TRAINVAL}")

    ae = AE3D(in_channels=IN_SHAPE[0], z_dim=Z_DIM, channels=CHANNELS, dropout_p=DROPOUT_P).to(DEVICE)
    ae.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    ln = LongitudinalCNModel.load(model_dir)

    seq = build_sequence_loader(VAL_CSV, load_images=True, shuffle=False, min_scans=MIN_SCANS_TRAINVAL)
    subs = _encode_subjects(ae, seq)
    if not subs:
        raise RuntimeError(f"No VAL subjects after filtering with MIN_SCANS_TRAINVAL={MIN_SCANS_TRAINVAL}")

    rows = []
    for sid, d in subs.items():
        res = ln.score_subject(d["latents"], d["ages"])
        rows.append({
            "subject_id": sid,
            "score": res["score"],
            "score_traj": res["score_traj"],
            "score_res": res["score_res"],
            "age_last": res["age_last"],
            "n_scans": res["n_scans"],
        })
    df = pd.DataFrame(rows).sort_values("score", ascending=False)
    df.to_csv(os.path.join(out_dir, "subject_scores.csv"), index=False)
    print(f"[VAL] Wrote: {os.path.join(out_dir, 'subject_scores.csv')}")

if __name__ == "__main__":
    main()
