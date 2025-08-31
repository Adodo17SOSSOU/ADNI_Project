import os
import sys
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

# Append path for model
sys.path.append("/tsi/medical/SSL-Brain/simclr-grid/networks")
from simclr_model import SimCLR3D

# ========== CONFIG ==========
CSV_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split_unique"  # NEW CSVs
OUTPUT_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/features_unique"  # NEW feature save dir
CHECKPOINT = "/tsi/medical/SSL-Brain/simclr-grid/checkpoints/grid_bs4_temp0.1/pretrained_encoder.pt"

DATASETS = {
    "train": "train_metadata_unique.csv",
    "test_cn": "test_cn_unique.csv",
    "test_ad": "test_ad_unique.csv"
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========== LOAD MODEL ==========
print("🔹 Loading pretrained encoder...")
model = SimCLR3D(out_dim=128)
checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
model.load_state_dict(checkpoint)
model.to(DEVICE)
model.eval()

# Freeze encoder only
for param in model.parameters():
    param.requires_grad = False
encoder = model.encoder
encoder.eval()

# ========== FEATURE EXTRACTION FUNCTION ==========
def extract_features(csv_path, out_dir):
    print(f"\n🔸 Processing: {csv_path}")
    df = pd.read_csv(csv_path)
    assert "Absolute Path" in df.columns, " Missing 'Absolute Path' column"

    os.makedirs(out_dir, exist_ok=True)
    saved, failed = 0, 0

    for _, row in tqdm(df.iterrows(), total=len(df)):
        try:
            npy_path = row["Absolute Path"]
            subject_id = row["Subject ID"].replace("/", "_")
            image_id = str(row["Image ID"])
            out_path = os.path.join(out_dir, f"{subject_id}_{image_id}_feat.npy")

            if os.path.exists(out_path):
                continue

            img = np.load(npy_path)
            while img.ndim > 3:
                img = np.squeeze(img, axis=0)
            if img.ndim != 3:
                raise ValueError(f"Invalid shape: {img.shape}")

            x = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                feat = encoder(x).squeeze().cpu().numpy()

            np.save(out_path, feat)
            saved += 1
        except Exception as e:
            print(f" Failed: {row.get('Subject ID', '???')} → {e}")
            failed += 1

    print(f" Done: {saved} saved | {failed} failed → {out_dir}")

# ========== RUN ==========
for name, csv_file in DATASETS.items():
    csv_path = os.path.join(CSV_ROOT, csv_file)
    out_dir = os.path.join(OUTPUT_ROOT, name)
    extract_features(csv_path, out_dir)

print(f"\n All features saved in: {OUTPUT_ROOT}")

