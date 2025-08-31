# backbone_ae.py
# Lightweight 3D convolutional autoencoder for 1x96x96x96 MRI volumes.
# Exposes AE3D model and simple forward/encode utilities.

import os
import math
from typing import Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------
# CONSTANTS (edit here)
# -----------------------
IN_SHAPE = (1, 96, 96, 96)  # (C, D, H, W)
Z_DIM = 128                 # latent dimension used downstream
CHANNELS = [16, 32, 64, 128]
DROPOUT_P = 0.1             # set >0.0 for MC-dropout (uncertainty nice-to-have)
WEIGHT_DECAY = 1e-4
ACT = "silu"                # or "lrelu"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------
# Blocks
# -----------------------

def _act():
    return nn.SiLU(inplace=True) if ACT == "silu" else nn.LeakyReLU(0.1, inplace=True)

class ConvBlock3d(nn.Module):
    def __init__(self, c_in, c_out, stride=1, norm=True, dropout_p=0.0):
        super().__init__()
        self.conv = nn.Conv3d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm = nn.GroupNorm(num_groups=min(8, c_out), num_channels=c_out) if norm else nn.Identity()
        self.act = _act()
        self.drop = nn.Dropout3d(dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop(x)
        return x

class DeconvBlock3d(nn.Module):
    def __init__(self, c_in, c_out, stride=1, norm=True, dropout_p=0.0):
        super().__init__()
        if stride == 2:
            self.deconv = nn.ConvTranspose3d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False)
        else:
            self.deconv = nn.Conv3d(c_in, c_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm = nn.GroupNorm(num_groups=min(8, c_out), num_channels=c_out) if norm else nn.Identity()
        self.act = _act()
        self.drop = nn.Dropout3d(dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x):
        x = self.deconv(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop(x)
        return x

# -----------------------
# Model
# -----------------------

class AE3D(nn.Module):
    """
    96 -> 48 -> 24 -> 12 -> 6 (4 downsamples), then linear to Z_DIM.
    Symmetric decoder with transposed convolutions to 96³.
    """
    def __init__(self, in_channels=1, z_dim=Z_DIM, channels=CHANNELS, dropout_p=DROPOUT_P):
        super().__init__()
        c1, c2, c3, c4 = channels

        # Encoder
        self.enc1a = ConvBlock3d(in_channels, c1, stride=1, dropout_p=dropout_p)
        self.enc1b = ConvBlock3d(c1, c1, stride=2, dropout_p=dropout_p)   # 96 -> 48
        self.enc2a = ConvBlock3d(c1, c2, stride=1, dropout_p=dropout_p)
        self.enc2b = ConvBlock3d(c2, c2, stride=2, dropout_p=dropout_p)   # 48 -> 24
        self.enc3a = ConvBlock3d(c2, c3, stride=1, dropout_p=dropout_p)
        self.enc3b = ConvBlock3d(c3, c3, stride=2, dropout_p=dropout_p)   # 24 -> 12
        self.enc4a = ConvBlock3d(c3, c4, stride=1, dropout_p=dropout_p)
        self.enc4b = ConvBlock3d(c4, c4, stride=2, dropout_p=dropout_p)   # 12 -> 6

        # Bottleneck tensor size: (c4, 6, 6, 6)
        self.bottleneck_shape = (c4, 6, 6, 6)
        self.flatten_dim = c4 * 6 * 6 * 6
        self.fc_mu = nn.Linear(self.flatten_dim, z_dim)
        self.fc_unflatten = nn.Linear(z_dim, self.flatten_dim)

        # Decoder
        self.dec4 = DeconvBlock3d(c4, c3, stride=2, dropout_p=dropout_p)  # 6 -> 12
        self.dec3 = DeconvBlock3d(c3, c2, stride=2, dropout_p=dropout_p)  # 12 -> 24
        self.dec2 = DeconvBlock3d(c2, c1, stride=2, dropout_p=dropout_p)  # 24 -> 48
        self.dec1 = DeconvBlock3d(c1, c1, stride=2, dropout_p=dropout_p)  # 48 -> 96
        self.out_conv = nn.Conv3d(c1, in_channels, kernel_size=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc1b(self.enc1a(x))
        h = self.enc2b(self.enc2a(h))
        h = self.enc3b(self.enc3a(h))
        h = self.enc4b(self.enc4a(h))
        h = h.view(h.size(0), -1)
        z = self.fc_mu(h)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_unflatten(z)
        h = h.view(z.size(0), *self.bottleneck_shape)
        h = self.dec4(h)
        h = self.dec3(h)
        h = self.dec2(h)
        h = self.dec1(h)
        x_rec = self.out_conv(h)  # identity range (inputs are z-scored)
        return x_rec

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        xr = self.decode(z)
        return xr, z

# -----------------------
# Utils
# -----------------------

def reconstruction_loss(xr: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    Robust loss: 0.8 * L1 + 0.2 * MSE
    Inputs are z-scored; do not use sigmoid.
    """
    l1 = torch.mean(torch.abs(xr - x))
    l2 = torch.mean((xr - x) ** 2)
    return 0.8 * l1 + 0.2 * l2

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# -----------------------
# Self-test
# -----------------------

if __name__ == "__main__":
    # quick sanity check: single forward with random data
    torch.manual_seed(0)
    x = torch.randn(2, *IN_SHAPE).to(DEVICE)
    model = AE3D(in_channels=IN_SHAPE[0], z_dim=Z_DIM, channels=CHANNELS, dropout_p=DROPOUT_P).to(DEVICE)
    xr, z = model(x)
    print("Input:", tuple(x.shape))
    print("Reconstruction:", tuple(xr.shape))
    print("Latent:", tuple(z.shape))
    print("Params (M):", round(count_parameters(model) / 1e6, 2))
    print("Loss:", float(reconstruction_loss(xr, x).item()))
