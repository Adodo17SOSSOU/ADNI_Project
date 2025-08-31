# -*- coding: utf-8 -*-
"""
3D MSC backbone: masked inpainting (Huber on masked patches) + SimSiam contrastive head.
Encodes to z=512. Also provides encode_latents() for downstream.
"""
import os, math, random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

from .transforms_3d import augment_strong
from .masked_patches import patchify, unpatchify, PATCH, GRID
from .utils import cosine_warmup_lambda

# ======== CONSTANTS ========
Z_DIM = 512
EPOCHS = 200
LR = 3e-4
WEIGHT_DECAY = 1e-5
GRAD_CLIP_NORM = 5.0
WARMUP_EPOCHS = 2
MASK_RATIO = 0.75
LAMBDA_MAE = 1.0
LAMBDA_SIAM = 0.2

# ======== Model ========
class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, groups=8, p_drop=0.1):
        super().__init__()
        self.conv = nn.Conv3d(c_in, c_out, 3, padding=1)
        self.gn = nn.GroupNorm(num_groups=min(groups, c_out), num_channels=c_out)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout3d(p=p_drop)
    def forward(self, x): return self.drop(self.act(self.gn(self.conv(x))))

class Encoder3D(nn.Module):
    def __init__(self):
        super().__init__()
        ch = [32,64,128,256,512]
        self.e1 = nn.Sequential(ConvBlock(1,ch[0]), ConvBlock(ch[0],ch[0]))
        self.d1 = nn.Conv3d(ch[0], ch[1], 4,2,1)   # 96->48
        self.e2 = nn.Sequential(ConvBlock(ch[1],ch[1]))
        self.d2 = nn.Conv3d(ch[1], ch[2], 4,2,1)   # 48->24
        self.e3 = nn.Sequential(ConvBlock(ch[2],ch[2]))
        self.d3 = nn.Conv3d(ch[2], ch[3], 4,2,1)   # 24->12
        self.e4 = nn.Sequential(ConvBlock(ch[3],ch[3]))
        self.d4 = nn.Conv3d(ch[3], ch[4], 4,2,1)   # 12->6
        self.e5 = nn.Sequential(ConvBlock(ch[4],ch[4]))
        self.pool = nn.AdaptiveAvgPool3d((3,3,3))
        self.fc = nn.Linear(ch[4]*27, Z_DIM)
    def forward(self, x):
        x = self.e1(x); x = F.silu(self.d1(x))
        x = self.e2(x); x = F.silu(self.d2(x))
        x = self.e3(x); x = F.silu(self.d3(x))
        x = self.e4(x); x = F.silu(self.d4(x))
        x = self.e5(x); x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class DecoderMasked(nn.Module):
    """Small decoder to reconstruct masked patches only."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(Z_DIM, 512*3*3*3)
        self.up1 = nn.ConvTranspose3d(512, 256, 4,2,1) # 3->6
        self.up2 = nn.ConvTranspose3d(256, 128, 4,2,1) # 6->12
        self.up3 = nn.ConvTranspose3d(128, 64,  4,2,1) # 12->24
        self.up4 = nn.ConvTranspose3d(64,  32,  4,2,1) # 24->48
        self.up5 = nn.ConvTranspose3d(32,  1,   4,2,1) # 48->96
        self.conv = nn.Conv3d(1, 1, 1)
    def forward(self, z):
        x = self.fc(z).view(z.size(0), 512, 3,3,3)
        x = F.silu(self.up1(x))
        x = F.silu(self.up2(x))
        x = F.silu(self.up3(x))
        x = F.silu(self.up4(x))
        x = self.up5(x)
        return self.conv(x)

class MLP(nn.Module):
    def __init__(self, in_dim, hidden=2048, out_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim),
        )
    def forward(self, x): return self.net(x)

class Predictor(nn.Module):
    def __init__(self, dim=512, hidden=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
        )
    def forward(self, x): return self.net(x)

class MSCModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder3D()
        self.decoder = DecoderMasked()
        self.proj = MLP(Z_DIM, 2048, 512)
        self.pred = Predictor(512, 2048)
    def forward(self, x):
        z = self.encoder(x)         # [B, Z_DIM]
        rec = self.decoder(z)       # [B,1,96,96,96]
        p = self.pred(self.proj(z)) # [B,512]
        with torch.no_grad():
            q = self.proj(z).detach()
        return rec, z, p, q

# ======== Losses ========
def huber_loss_masked(recon, target, mask_idx):
    # compute Hubers only on masked patches
    B = target.size(0)
    tgt_p = patchify(target)           # [B,N,P^3]
    rec_p = patchify(recon)
    loss = 0.0; count = 0
    for b in range(B):
        m = mask_idx[b]  # tensor of indices
        if m.numel()==0: continue
        diff = torch.abs(rec_p[b, m] - tgt_p[b, m])
        beta = 0.5
        l = torch.where(diff < beta, 0.5*diff**2/beta, diff - 0.5*beta).mean()
        loss = loss + l; count += 1
    return loss / max(1, count)

def simsiam_loss(p1, z2, p2, z1):
    # cosine similarity loss with stop-grad on z
    z1 = z1.detach(); z2 = z2.detach()
    def _cos(a,b): return - F.cosine_similarity(a, b, dim=1).mean()
    return 0.5 * (_cos(p1, z2) + _cos(p2, z1))

# ======== Train / Encode ========
def _make_two_views(x):
    return augment_strong(x), augment_strong(x)

def _make_masks(B, N, ratio, device):
    # for each sample, choose M indices to mask
    M = int(N * ratio)
    idxs = []
    for _ in range(B):
        perm = torch.randperm(N, device=device)
        idxs.append(perm[:M])
    return idxs

def train_msc(train_loader: DataLoader, val_loader: DataLoader, device: str, out_dir: str):
    model = MSCModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = GradScaler(device='cuda' if device.startswith('cuda') else 'cpu',
                        enabled=device.startswith('cuda'))
    num_steps = EPOCHS * len(train_loader)
    warmup_steps = WARMUP_EPOCHS * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: cosine_warmup_lambda(s, warmup_steps, num_steps)
    )
    best_val = float("inf")
    os.makedirs(out_dir, exist_ok=True)

    for epoch in range(1, EPOCHS+1):
        model.train(); tl=0.0
        for batch in train_loader:
            x = batch["volume"].float().to(device, non_blocking=True)  # [B,1,96,96,96]
            x1, x2 = _make_two_views(x)
            mask_idx = _make_masks(x.size(0), GRID**3, MASK_RATIO, device)
            opt.zero_grad(set_to_none=True)
            with autocast(device_type='cuda', enabled=device.startswith('cuda')):
                r1, z1, p1, q1 = model(x1)
                r2, z2, p2, q2 = model(x2)
                # masked inpainting on BOTH views (same masks)
                l_mae = huber_loss_masked(r1, x, mask_idx) + huber_loss_masked(r2, x, mask_idx)
                # simsiam (cross-view)
                l_siam = simsiam_loss(p1, q2, p2, q1)
                loss = LAMBDA_MAE*l_mae + LAMBDA_SIAM*l_siam
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item()
        tl /= max(1,len(train_loader))

        # simple val: masked inpainting only
        model.eval(); vl=0.0
        with torch.no_grad(), autocast(device_type='cuda', enabled=device.startswith('cuda')):
            for batch in val_loader:
                x = batch["volume"].float().to(device, non_blocking=True)
                x1, _ = _make_two_views(x)
                mask_idx = _make_masks(x.size(0), GRID**3, MASK_RATIO, device)
                r1, z1, p1, q1 = model(x1)
                vl += huber_loss_masked(r1, x, mask_idx).item()
        vl /= max(1,len(val_loader))
        print(f"[MSC] Epoch {epoch:03d}/{EPOCHS} | train {tl:.4f} | val {vl:.4f}")

        torch.save(model.state_dict(), os.path.join(out_dir, "msc_last.pt"))
        if vl < best_val:
            best_val = vl
            torch.save(model.state_dict(), os.path.join(out_dir, "msc_best.pt"))
    return model

@torch.no_grad()
def encode_latents(model: MSCModel, loader: DataLoader, device: str):
    model.eval()
    rows = []
    for batch in loader:
        x = batch["volume"].float().to(device, non_blocking=True)
        z = model.encoder(x)
        z = z.detach().cpu().numpy()
        for i in range(z.shape[0]):
            rows.append({
                "subject_id": batch["subject_id"][i],
                "age": float(batch["age"][i]),
                "diagnosis": batch["diagnosis"][i],
                "path": batch["path"][i],
                "z": z[i].astype('float32'),
            })
    return rows
