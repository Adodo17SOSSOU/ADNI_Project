# -*- coding: utf-8 -*-
"""
New fit:
A) Train MSC encoder (masked inpainting + SimSiam)
B) Encode CN-train / CN-val latents
C) Fit PCA256 + Age-orth grid + PCA64 + LDS + GP + Gate; persist state
"""
import os, torch
from .utils import set_seed, make_run_dir, save_pickle, save_json
from .datasets import make_loaders
from .backbone_msc import train_msc, MSCModel, encode_latents
from .state_build import build_and_fit

# ======== CONSTANTS ========
TRAIN_CSV = "data/metadata/train.csv"   # CN only
VAL_CSV   = "data/metadata/val.csv"     # CN only
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RUN_DIR_OVERRIDE = None

def main():
    set_seed()
    run_dir = RUN_DIR_OVERRIDE or make_run_dir()
    os.makedirs(run_dir, exist_ok=True)
    print(f"[FIT] Run dir: {run_dir}")

    # loaders
    train_loader, val_loader = make_loaders(TRAIN_CSV, VAL_CSV)

    # A) train MSC
    model = train_msc(train_loader, val_loader, device=DEVICE, out_dir=run_dir)

    # B) encode latents
    # reload best
    model = MSCModel().to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(run_dir, "msc_best.pt"), map_location=DEVICE))
    tr_rows = encode_latents(model, train_loader, DEVICE)
    va_rows = encode_latents(model, val_loader, DEVICE)
    save_pickle(tr_rows, os.path.join(run_dir, "latents_train.pkl"))
    save_pickle(va_rows, os.path.join(run_dir, "latents_val.pkl"))

    # C) build state
    _ = build_and_fit(run_dir, tr_rows, va_rows, q=0.90)

    save_json({"train_csv": TRAIN_CSV, "val_csv": VAL_CSV, "run_dir": run_dir, "device": DEVICE},
              os.path.join(run_dir, "manifest.json"))
    print("[FIT] Done.")

if __name__ == "__main__":
    main()
