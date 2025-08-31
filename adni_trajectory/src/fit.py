# src/fit.py  (v3 — NO EARLY STOPPING; uses MIN_SCANS_TRAINVAL)
# Trains the 3D AE on CN-train with robust loss, light 3D augmentations, cosine LR with warmup, AMP.
# Runs for a fixed number of epochs (no early stopping). Then fits the CN-only longitudinal model.

import os
import json
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from src.datasets import (
    set_seed, build_ae_loader, build_sequence_loader, MIN_SCANS_TRAINVAL
)
from src.backbone_ae import AE3D, IN_SHAPE, Z_DIM, CHANNELS, DROPOUT_P, WEIGHT_DECAY
from src.longitudinal_model import LongitudinalCNModel, PCA_DIM

# -----------------------
# CONSTANTS (edit here)
# -----------------------
RANDOM_SEED = 42
RUN_ROOT = "experiments"
RUN_NAME = "run_" + datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = os.path.join(RUN_ROOT, RUN_NAME)

TRAIN_CSV = "data/metadata/train.csv"   # CN-only
VAL_CSV   = "data/metadata/val.csv"     # CN-only

# AE training (fixed-epoch)
EPOCHS = 60
LR_BASE = 3e-4
WARMUP_EPOCHS = 2
GRAD_CLIP = 5.0
USE_AMP = True  # mixed precision

# Augmentations (train only)
AUG_FLIP = True
AUG_INTENSITY_SCALE = (0.9, 1.1)
AUG_INTENSITY_SHIFT = (-0.05, 0.05)
AUG_BIASFIELD_PROB = 0.8   # low-frequency multiplicative field
AUG_NOISE_STD = 0.02       # additive Gaussian noise (on z-scored inputs)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------
# Helpers
# -----------------------

def _prepare_run_dir():
    os.makedirs(RUN_DIR, exist_ok=True)
    os.makedirs(os.path.join(RUN_DIR, "checkpoints"), exist_ok=True)
    with open(os.path.join(RUN_DIR, "config.json"), "w") as f:
        json.dump({
            "seed": RANDOM_SEED,
            "epochs": EPOCHS,
            "lr_base": LR_BASE,
            "warmup_epochs": WARMUP_EPOCHS,
            "pca_dim": PCA_DIM,
            "z_dim": Z_DIM,
            "ae_channels": CHANNELS,
            "min_scans_trainval": MIN_SCANS_TRAINVAL,
            "use_amp": USE_AMP,
            "early_stopping": False,
            "augs": dict(
                flip=AUG_FLIP,
                intensity_scale=AUG_INTENSITY_SCALE,
                intensity_shift=AUG_INTENSITY_SHIFT,
                biasfield_prob=AUG_BIASFIELD_PROB,
                noise_std=AUG_NOISE_STD,
            ),
        }, f, indent=2)

def _bias_field_like(x, grid=12):
    """Smooth multiplicative bias field ~1.0 +/- ~10% via trilinear upsampling."""
    b, _, d, h, w = x.shape
    device = x.device
    gD = max(3, d // grid); gH = max(3, h // grid); gW = max(3, w // grid)
    coarse = torch.randn(b, 1, gD, gH, gW, device=device) * 0.2
    field = torch.nn.functional.interpolate(coarse, size=(d, h, w), mode="trilinear", align_corners=False)
    field = torch.tanh(field) * 0.1 + 1.0  # in ~[0.9,1.1]
    return field

def _augment_batch(x):
    """x: [B,1,96,96,96], already z-scored."""
    B = x.size(0)
    if AUG_FLIP:
        if torch.rand(1).item() < 0.5: x = torch.flip(x, dims=[2])
        if torch.rand(1).item() < 0.5: x = torch.flip(x, dims=[3])
        if torch.rand(1).item() < 0.5: x = torch.flip(x, dims=[4])
    if AUG_INTENSITY_SCALE is not None:
        s_lo, s_hi = AUG_INTENSITY_SCALE
        scales = torch.empty(B, 1, 1, 1, 1, device=x.device).uniform_(s_lo, s_hi)
        x = x * scales
    if AUG_INTENSITY_SHIFT is not None:
        t_lo, t_hi = AUG_INTENSITY_SHIFT
        shifts = torch.empty(B, 1, 1, 1, 1, device=x.device).uniform_(t_lo, t_hi)
        x = x + shifts
    if torch.rand(1).item() < AUG_BIASFIELD_PROB:
        x = x * _bias_field_like(x)
    if AUG_NOISE_STD and AUG_NOISE_STD > 0:
        x = x + torch.randn_like(x) * AUG_NOISE_STD
    return x

def _encode_subjects(model: AE3D, seq_loader):
    """sid -> {'latents':[T,D], 'ages':[T], 'diagnoses':[T]}"""
    model.eval()
    out = {}
    with torch.no_grad():
        for batch in seq_loader:
            sid = batch["subject_id"]
            ages = batch["ages"].numpy()
            diags = batch["diagnoses"]
            latents = []
            for img in batch["images"]:
                x = img.unsqueeze(0).to(DEVICE)
                with torch.cuda.amp.autocast(enabled=USE_AMP):
                    _, z = model(x)
                latents.append(z.squeeze(0).cpu().numpy())
            out[sid] = {"latents": np.stack(latents, 0), "ages": ages, "diagnoses": np.array(diags)}
    return out

# -----------------------
# Train / Val loops
# -----------------------

def _train_epoch(model, loader, opt, scaler):
    model.train()
    total = 0.0; n = 0
    for batch in loader:
        x = batch["image"].to(DEVICE)
        x_aug = _augment_batch(x)
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=USE_AMP):
            xr, _ = model(x_aug)
            loss = F.smooth_l1_loss(xr, x, beta=0.5)  # Huber
        scaler.scale(loss).backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(opt); scaler.update()
        total += float(loss.item()); n += 1
    return total / max(n, 1)

def _eval_epoch(model, loader):
    model.eval()
    total = 0.0; n = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(DEVICE)
            with torch.cuda.amp.autocast(enabled=USE_AMP):
                xr, _ = model(x)
                loss = F.smooth_l1_loss(xr, x, beta=0.5)
            total += float(loss.item()); n += 1
    return total / max(n, 1)

# -----------------------
# Main
# -----------------------

def main():
    set_seed(RANDOM_SEED)
    torch.backends.cudnn.benchmark = True
    _prepare_run_dir()

    # Data (enforce ≥ MIN_SCANS_TRAINVAL for train/val)
    train_loader = build_ae_loader(TRAIN_CSV, min_scans=MIN_SCANS_TRAINVAL)
    val_loader   = build_ae_loader(VAL_CSV,   min_scans=MIN_SCANS_TRAINVAL)

    # Model + optim + sched
    model = AE3D(in_channels=IN_SHAPE[0], z_dim=Z_DIM, channels=CHANNELS, dropout_p=DROPOUT_P).to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=LR_BASE, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, EPOCHS - WARMUP_EPOCHS), eta_min=LR_BASE * 0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    best_val = float("inf")

    for ep in range(1, EPOCHS + 1):
        # Linear warmup
        if ep <= WARMUP_EPOCHS:
            for g in opt.param_groups:
                g["lr"] = LR_BASE * ep / max(1, WARMUP_EPOCHS)

        tr = _train_epoch(model, train_loader, opt, scaler)
        va = _eval_epoch(model, val_loader)
        print(f"[AE] epoch {ep:02d} | lr {opt.param_groups[0]['lr']:.2e} | train {tr:.4f} | val {va:.4f}")

        if ep > WARMUP_EPOCHS:
            sched.step()

        # Save best so far
        if va < best_val - 1e-6:
            best_val = va
            torch.save(model.state_dict(), os.path.join(RUN_DIR, "checkpoints", "ae_best.pt"))

    # Always save the last weights too
    torch.save(model.state_dict(), os.path.join(RUN_DIR, "checkpoints", "ae_last.pt"))

    # Load best for feature extraction
    model.load_state_dict(torch.load(os.path.join(RUN_DIR, "checkpoints", "ae_best.pt"), map_location=DEVICE))

    # Encode CN-train and CN-val with ≥ MIN_SCANS_TRAINVAL
    train_seq = build_sequence_loader(TRAIN_CSV, load_images=True, shuffle=False, min_scans=MIN_SCANS_TRAINVAL)
    val_seq   = build_sequence_loader(VAL_CSV,   load_images=True, shuffle=False, min_scans=MIN_SCANS_TRAINVAL)
    cn_train_subjects = _encode_subjects(model, train_seq)
    cn_val_subjects   = _encode_subjects(model, val_seq)

    # Fit longitudinal model
    ln = LongitudinalCNModel().fit(cn_train_subjects, cn_val_subjects)
    ln.save(os.path.join(RUN_DIR, "model"))

    # Manifest
    with open(os.path.join(RUN_DIR, "manifest.json"), "w") as f:
        json.dump({
            "train_csv": TRAIN_CSV,
            "val_csv": VAL_CSV,
            "ae_best": "checkpoints/ae_best.pt",
            "ae_last": "checkpoints/ae_last.pt",
            "model_dir": "model"
        }, f, indent=2)

    print(f"[FIT] Done. Artifacts saved to: {RUN_DIR}")

if __name__ == "__main__":
    main()
