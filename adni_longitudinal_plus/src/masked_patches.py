# -*- coding: utf-8 -*-
import torch

# ======== CONSTANTS ========
PATCH = 8  # 96/8 = 12
GRID = 12

def patchify(x: torch.Tensor):
    """
    x: [B,1,96,96,96] -> patches [B, N, P^3], N=12*12*12, P=8
    """
    B, C, D, H, W = x.shape
    assert (D,H,W)==(96,96,96)
    p = PATCH
    x = x.unfold(2,p,p).unfold(3,p,p).unfold(4,p,p)  # [B,1,12,12,12,p,p,p]
    x = x.contiguous().view(B, C, GRID, GRID, GRID, p, p, p)
    x = x.permute(0,2,3,4,1,5,6,7).contiguous().view(B, GRID*GRID*GRID, C*p*p*p)
    return x  # [B,N,Dflat]

def unpatchify(patches: torch.Tensor):
    """
    patches: [B,N,P^3] -> [B,1,96,96,96]
    """
    B, N, PP = patches.shape
    p = PATCH; assert N == GRID**3 and PP == p**3
    x = patches.view(B, GRID, GRID, GRID, 1, p, p, p).permute(0,4,1,5,2,6,3,7).contiguous()
    x = x.view(B, 1, GRID*p, GRID*p, GRID*p)
    return x
