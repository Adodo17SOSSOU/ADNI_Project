# datasets.py
# Loads 3D T1 MRI volumes stored as .npy shaped (1, 96, 96, 96)
# Provides per-scan batches (for AE) and per-subject sequences (for longitudinal fitting/eval)

import os
import random
import numpy as np
import pandas as pd
from typing import List
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader

# -----------------------
# CONSTANTS (edit here)
# -----------------------
RANDOM_SEED = 42

# Min #scans/subject (separate for train/val vs test so you can toggle coverage)
MIN_SCANS_TRAINVAL = 5
MIN_SCANS_TEST     = 5
# Back-compat default used where a single value is expected
MIN_SCANS_PER_SUBJECT = MIN_SCANS_TRAINVAL

NUM_WORKERS = 4
PIN_MEMORY = True
AE_BATCH_SIZE = 4
SEQ_BATCH_SIZE = 1
STANDARDIZE_PER_SCAN = True

# Robust z-score settings
CLIP_AFTER_ZSCORE = 8.0
ROBUST_EPS = 1e-6
NZ_MIN_COUNT = 1024

# -----------------------
# Utilities
# -----------------------

def set_seed(seed: int = RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def _zscore_per_scan(x: np.ndarray) -> np.ndarray:
    """
    Robust per-scan standardization on NON-ZERO voxels with fallback to mean/std.
    Clips to [-CLIP_AFTER_ZSCORE, CLIP_AFTER_ZSCORE].
    x: (1, D, H, W)
    """
    x = x.astype(np.float32, copy=False)
    nz = x[x != 0]
    if nz.size >= NZ_MIN_COUNT:
        m = float(np.median(nz))
        mad = float(np.median(np.abs(nz - m)))
        scale = max(ROBUST_EPS, 1.4826 * mad)
    else:
        m = float(np.mean(x))
        s = float(np.std(x))
        scale = max(ROBUST_EPS, s)
    z = (x - m) / scale
    z = np.clip(z, -CLIP_AFTER_ZSCORE, CLIP_AFTER_ZSCORE)
    return z.astype(np.float32)

def _read_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"path", "subject_id", "age", "diagnosis"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")
    df["path"] = df["path"].astype(str)
    df["subject_id"] = df["subject_id"].astype(str)
    df["age"] = df["age"].astype(float)
    df["diagnosis"] = df["diagnosis"].astype(str)
    df = df.sort_values(["subject_id", "age"]).reset_index(drop=True)
    return df

def _filter_min_scans(df: pd.DataFrame, min_scans: int) -> pd.DataFrame:
    counts = df.groupby("subject_id")["path"].count()
    keep_ids = set(counts[counts >= min_scans].index)
    return df[df["subject_id"].isin(keep_ids)].reset_index(drop=True)

@dataclass
class ScanRecord:
    path: str
    subject_id: str
    age: float
    diagnosis: str
    row_index: int

# -----------------------
# Datasets
# -----------------------

class CNScanDataset(Dataset):
    """
    Per-scan dataset for training the autoencoder on CN-only data.
    Yields: {'image', 'age', 'subject_id', 'idx'}
    """
    def __init__(self, csv_path: str, min_scans: int = MIN_SCANS_TRAINVAL):
        self.df = _read_csv(csv_path)
        cn_df = self.df[self.df["diagnosis"] == "CN"].copy()
        cn_df = _filter_min_scans(cn_df, min_scans)
        if len(cn_df) == 0:
            raise ValueError("No CN scans after filtering by min_scans.")
        self.df = cn_df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        arr = np.load(row["path"])  # (1, 96, 96, 96)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        if arr.shape != (1, 96, 96, 96):
            raise ValueError(f"Unexpected shape {arr.shape} in {row['path']} (expected (1,96,96,96))")
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in {row['path']}")
        if STANDARDIZE_PER_SCAN:
            arr = _zscore_per_scan(arr)
        return {
            "image": torch.from_numpy(arr),
            "age": float(row["age"]),
            "subject_id": row["subject_id"],
            "idx": int(i),
        }

class SubjectSequenceDataset(Dataset):
    """
    Subject-level sequences (variable length).
    Yields: {'images' (list tensors), 'ages' (T,), 'diagnoses' (list[str]), 'subject_id', 'rows'}
    """
    def __init__(self, csv_path: str, load_images: bool = True, min_scans: int = MIN_SCANS_PER_SUBJECT):
        df = _read_csv(csv_path)
        df = _filter_min_scans(df, min_scans)
        self.load_images = load_images

        groups = []
        for _, g in df.groupby("subject_id", sort=True):
            g = g.sort_values("age")
            recs = [ScanRecord(r["path"], r["subject_id"], float(r["age"]), r["diagnosis"], int(idx))
                    for idx, r in g.iterrows()]
            groups.append(recs)
        self.subjects: List[List[ScanRecord]] = groups

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, i: int):
        recs = self.subjects[i]
        ages = torch.tensor([r.age for r in recs], dtype=torch.float32)
        diagnoses = [r.diagnosis for r in recs]
        rows = [r.row_index for r in recs]

        images: List[torch.Tensor] = []
        if self.load_images:
            for r in recs:
                arr = np.load(r.path)
                if arr.dtype != np.float32:
                    arr = arr.astype(np.float32)
                if arr.shape != (1, 96, 96, 96):
                    raise ValueError(f"Unexpected shape {arr.shape} in {r.path} (expected (1,96,96,96))")
                if not np.isfinite(arr).all():
                    raise ValueError(f"Non-finite values in {r.path}")
                if STANDARDIZE_PER_SCAN:
                    arr = _zscore_per_scan(arr)
                images.append(torch.from_numpy(arr))
        return {
            "images": images,
            "ages": ages,
            "diagnoses": diagnoses,
            "subject_id": recs[0].subject_id,
            "rows": rows
        }

# -----------------------
# Dataloader helpers
# -----------------------

def build_ae_loader(csv_path: str, shuffle: bool = True, min_scans: int = MIN_SCANS_TRAINVAL) -> DataLoader:
    ds = CNScanDataset(csv_path, min_scans=min_scans)
    return DataLoader(ds, batch_size=AE_BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

def build_sequence_loader(csv_path: str, load_images: bool = True, shuffle: bool = False,
                          min_scans: int = MIN_SCANS_PER_SUBJECT) -> DataLoader:
    ds = SubjectSequenceDataset(csv_path, load_images=load_images, min_scans=min_scans)
    return DataLoader(ds, batch_size=SEQ_BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS,
                      pin_memory=PIN_MEMORY, collate_fn=lambda batch: batch[0])

# -----------------------
# Quick self-test
# -----------------------

if __name__ == "__main__":
    set_seed()

    TRAIN_CSV = "data/metadata/train.csv"
    VAL_CSV   = "data/metadata/val.csv"
    TEST_CSV  = "data/metadata/test.csv"

    if os.path.exists(TRAIN_CSV):
        print("AE loader sanity check...")
        ae_loader = build_ae_loader(TRAIN_CSV, min_scans=MIN_SCANS_TRAINVAL)
        b = next(iter(ae_loader))
        print("AE batch keys:", list(b.keys()))
        print("AE batch image shape:", tuple(b["image"].shape))

    if os.path.exists(VAL_CSV):
        print("Sequence loader sanity check...")
        seq_loader = build_sequence_loader(VAL_CSV, load_images=False, min_scans=MIN_SCANS_TRAINVAL)
        s = next(iter(seq_loader))
        print("Subject:", s["subject_id"], "T scans:", int(s["ages"].numel()))
        assert s["ages"].numel() >= MIN_SCANS_TRAINVAL, "Subject has fewer scans than MIN_SCANS_TRAINVAL"

        # Quick stats over all subjects in VAL
        lengths = [int(item["ages"].numel()) for item in build_sequence_loader(VAL_CSV, load_images=False, min_scans=MIN_SCANS_TRAINVAL)]
        print(f"VAL Subjects: {len(lengths)} | min T: {min(lengths)} | median T: {int(np.median(lengths))} | max T: {max(lengths)}")

    if os.path.exists(TEST_CSV):
        lengths_t = [int(item["ages"].numel()) for item in build_sequence_loader(TEST_CSV, load_images=False, min_scans=MIN_SCANS_TEST)]
        if lengths_t:
            print(f"TEST Subjects: {len(lengths_t)} | min T: {min(lengths_t)} | median T: {int(np.median(lengths_t))} | max T: {max(lengths_t)}")
