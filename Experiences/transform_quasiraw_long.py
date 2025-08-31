import os
import pandas as pd
import nibabel as nib
import numpy as np
import torch
from monai.transforms import (
    Compose, LoadImage, Orientation, CropForeground,
    ScaleIntensity, Spacing, Resize, ToTensor
)

# === Your MONAI transform function ===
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

transforms = get_transforms()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# === Paths ===
metadata_csv = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split/merged_metadata.csv"
nifti_dir = "/tsi/medical/SSL-Brain/ADNI-Carlo/Preprocessing/quasiraw_outputs"
output_npy_root = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/quasiraw_clean"
new_metadata_path = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split_quasiraw/quasiraw_metadata_long.csv"

# === Load original metadata ===
df = pd.read_csv(metadata_csv)
df["Image ID"] = df["Image ID"].astype(str)
df["Subject ID"] = df["Subject ID"].astype(str)

# New metadata collection
new_metadata_rows = []

found, missing = 0, 0

for _, row in df.iterrows():
    image_id = row["Image ID"]
    subject_id = row["Subject ID"]
    age = row["Age"]
    group = row["Research Group"]

    nifti_file = f"I{image_id}_preproc-quasiraw_T1w.nii.gz"
    nifti_path = os.path.join(nifti_dir, nifti_file)

    if not os.path.exists(nifti_path):
        missing += 1
        continue

    try:
        # Transform
        img = transforms(nifti_path).to(device)
        npy_data = img.cpu().numpy()

        # Save output
        subject_dir = os.path.join(output_npy_root, subject_id)
        os.makedirs(subject_dir, exist_ok=True)
        npy_path = os.path.join(subject_dir, f"{image_id}.npy")
        np.save(npy_path, npy_data)

        # Append to new metadata
        new_metadata_rows.append([
            npy_path, subject_id, image_id, age, group
        ])
        found += 1
    except Exception as e:
        print(f" Error processing {nifti_file}: {e}")

# === Save new metadata CSV ===
columns = ["Absolute Path", "Subject ID", "Image ID", "Age", "Research Group"]
new_df = pd.DataFrame(new_metadata_rows, columns=columns)
os.makedirs(os.path.dirname(new_metadata_path), exist_ok=True)
new_df.to_csv(new_metadata_path, index=False)

print(f"\n Done! Processed: {found}, Missing: {missing}")
print(f" New metadata saved to: {new_metadata_path}")

