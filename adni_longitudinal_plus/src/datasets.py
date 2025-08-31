# -*- coding: utf-8 -*-
from typing import List, Dict
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# ======== CONSTANTS ========
SHAPE_REQ = (1,96,96,96)
CLIP_RANGE = (-8.0, 8.0)
BATCH_SIZE = 8
NUM_WORKERS = 4
PIN_MEMORY = True
MIN_SCANS_PER_SUBJECT = 2

def robust_znorm_nonzero(x: np.ndarray) -> np.ndarray:
    assert tuple(x.shape) == SHAPE_REQ, f"Expected shape {SHAPE_REQ}, got {x.shape}"
    x = x.astype(np.float32)
    nz = x[x != 0.0]
    if nz.size == 0: raise ValueError("All-zero volume encountered.")
    med = float(np.median(nz))
    mad = float(np.median(np.abs(nz - med)))
    scale = 1.4826 * mad if mad > 0 else (float(np.std(nz)) + 1e-6)
    x = (x - med) / (scale + 1e-6)
    x = np.clip(x, CLIP_RANGE[0], CLIP_RANGE[1])
    return x

class ScanDataset(Dataset):
    def __init__(self, csv_path: str, aug: bool = False):
        df = pd.read_csv(csv_path)
        assert {"path","subject_id","age","diagnosis"}.issubset(df.columns), "Missing required columns."
        self.df = df.reset_index(drop=True)
        self.aug = aug
    def __len__(self): return len(self.df)
    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        vol = np.load(row["path"])
        vol = robust_znorm_nonzero(vol)
        vol_t = torch.from_numpy(vol)  # [1,96,96,96]
        return {
            "volume": vol_t,
            "subject_id": str(row["subject_id"]),
            "age": float(row["age"]),
            "diagnosis": str(row["diagnosis"]),
            "path": str(row["path"]),
        }

def make_loaders(train_csv: str, val_csv: str):
    train_ds = ScanDataset(train_csv, aug=True)
    val_ds   = ScanDataset(val_csv,   aug=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    return train_loader, val_loader
