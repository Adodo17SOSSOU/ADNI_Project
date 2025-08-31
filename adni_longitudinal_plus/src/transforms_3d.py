# -*- coding: utf-8 -*-
from typing import Tuple
import torch
import torch.nn.functional as F
import random

# ======== CONSTANTS ========
AUG_FLIP: Tuple[bool,bool,bool] = (True, True, True)
AUG_INTENSITY_SCALE_RANGE: Tuple[float,float] = (0.85, 1.15)
AUG_INTENSITY_SHIFT_RANGE: Tuple[float,float] = (-0.06, 0.06)
AUG_BIASFIELD_MAX_ABS: float = 0.12
AUG_NOISE_STD: float = 0.02
BIASFIELD_COARSE_SHAPE = (1, 1, 4, 4, 4)
ELASTIC_COARSE = (1, 1, 4, 4, 4)  # displacement grid
ELASTIC_ALPHA = 2.0  # vox
ELASTIC_SIGMA = 6.0  # smoothing (handled by trilinear upsample)

def _bias_field(B, D, H, W, device):
    fields=[]
    for _ in range(B):
        coarse = torch.randn(BIASFIELD_COARSE_SHAPE, device=device, dtype=torch.float32)
        coarse = F.interpolate(coarse, size=(D,H,W), mode="trilinear", align_corners=True)[0,0]
        coarse = coarse / (coarse.std() + 1e-6)
        field  = (1.0 + (AUG_BIASFIELD_MAX_ABS * coarse).clamp(-AUG_BIASFIELD_MAX_ABS, AUG_BIASFIELD_MAX_ABS))
        fields.append(field.unsqueeze(0).unsqueeze(0))
    return torch.cat(fields, dim=0)  # [B,1,D,H,W]

def _elastic_grid(B, D, H, W, device):
    # low-res random displacement, upsampled
    disp = torch.randn(B, 3, ELASTIC_COARSE[2], ELASTIC_COARSE[3], ELASTIC_COARSE[4],
                       device=device, dtype=torch.float32) * ELASTIC_ALPHA
    disp = F.interpolate(disp, size=(D,H,W), mode="trilinear", align_corners=True)
    # normalize to [-1,1] grid coords
    gx, gy, gz = torch.meshgrid(
        torch.linspace(-1,1,D,device=device),
        torch.linspace(-1,1,H,device=device),
        torch.linspace(-1,1,W,device=device),
        indexing='ij'
    )
    grid = torch.stack([gx, gy, gz], dim=-1).unsqueeze(0).repeat(B,1,1,1,1)  # [B,D,H,W,3]
    # scale disp to grid coordinate system approx
    scale = torch.tensor([2.0/D, 2.0/H, 2.0/W], device=device).view(1,3,1,1,1)
    disp_grid = (disp * scale).permute(0,2,3,4,1)  # [B,D,H,W,3]
    return (grid + disp_grid).clamp(-1,1)

def augment_strong(x: torch.Tensor) -> torch.Tensor:
    """Two-view strong augmentation for SSL: flips, affine intensity, bias-field, mild elastic, noise."""
    assert x.dim()==5 and x.shape[1]==1
    B,_,D,H,W = x.shape
    device = x.device
    out = x.clone()

    # flips
    for ax,idx in enumerate([2,3,4]):
        if random.random()<0.5: out = torch.flip(out, dims=[idx])

    # scale/shift
    scale = torch.empty(B,1,1,1,1, device=device).uniform_(*AUG_INTENSITY_SCALE_RANGE)
    shift = torch.empty(B,1,1,1,1, device=device).uniform_(*AUG_INTENSITY_SHIFT_RANGE)
    out = out * scale + shift

    # bias-field
    out = out * _bias_field(B,D,H,W,device)

    # mild elastic (grid_sample expects shape [B,C,D,H,W])
    grid = _elastic_grid(B,D,H,W,device)
    out = F.grid_sample(out, grid, mode='bilinear', align_corners=True, padding_mode='border')

    # noise
    if AUG_NOISE_STD>0:
        out = out + torch.randn_like(out) * AUG_NOISE_STD
    return out
