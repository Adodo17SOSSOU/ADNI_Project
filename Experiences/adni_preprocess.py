import os
import numpy as np
import torch
from glob import glob
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from monai.transforms import (
    Compose, LoadImage, Orientation, EnsureChannelFirst,
    ScaleIntensity, CropForeground, Spacing, Resize, ToTensor
)

# ========== CONFIG ==========
INPUT_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/T1-Nifti"
OUTPUT_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/adni-preprocessed"
os.makedirs(OUTPUT_DIR, exist_ok=True)
MAX_WORKERS = 16 

# ========== MONAI TRANSFORMS ==========
# Need to re-initialize this in each process
def get_transforms():
    return Compose([
        LoadImage(image_only=True, ensure_channel_first=True),
        Orientation(axcodes="RAS"),
        CropForeground(select_fn=lambda x: x > 0),
        ScaleIntensity(),
        Spacing(pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
        Resize(spatial_size=(96, 96, 96), mode="trilinear"),
        ToTensor()
    ])

# ========== ONE FILE PROCESS ==========
def preprocess_nifti(path):
    try:
        fname = os.path.basename(path).lower()
        if not fname.startswith("i") or "mprage" in fname:
            return " skipped"

        subject_id = os.path.basename(os.path.dirname(path))
        image_id = os.path.splitext(os.path.basename(path))[0].lstrip("I").replace(".nii", "")

        out_dir = os.path.join(OUTPUT_DIR, subject_id)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{image_id}.npy")

        if os.path.exists(out_path):
            return f" exists {image_id}"

        transforms = get_transforms()
        image = transforms(path)
        image = (image - image.mean()) / (image.std() + 1e-8)
        np.save(out_path, image.numpy())

        return f" {subject_id}/{image_id}"
    except Exception as e:
        return f" error {path} — {e}"

# ========== FIND FILES ==========
nii_files = sorted(glob(os.path.join(INPUT_DIR, "*", "*.nii*")))
print(f" Found {len(nii_files)} NIfTI files. Starting parallel preprocessing...")

# ========== PARALLEL EXECUTION ==========
with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
    for result in tqdm(executor.map(preprocess_nifti, nii_files), total=len(nii_files)):
        print(result)

print(" All preprocessing done.")

