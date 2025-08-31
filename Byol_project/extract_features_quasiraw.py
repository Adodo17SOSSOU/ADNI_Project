import os
import sys
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch.nn as nn
from monai.networks.nets import resnet18

# ========== CONFIG ==========
CSV_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split_quasiraw"
OUTPUT_ROOT = "/tsi/medical/SSL-Brain/Byol_project/byol_features_quasiraw"
CHECKPOINT = "/tsi/medical/SSL-Brain/Byol_project/checkpoints/byol_bs4_lr1e-3/byol_pretrained_encoder.pt"

DATASETS = {
    "train": "train_metadata.csv",
    "test_cn": "test_cn.csv",
    "test_ad": "test_ad.csv"
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========== INLINE get_encoder FUNCTION ==========
def get_encoder():
    encoder = resnet18(
        spatial_dims=3,
        n_input_channels=1,
        num_classes=0
    )
    encoder.fc = nn.Identity()
    return encoder

# ========== LOAD ENCODER ==========
print(" Loading BYOL pretrained encoder...")
encoder = get_encoder()
checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
encoder.load_state_dict(checkpoint)
encoder.to(DEVICE)
encoder.eval()

for param in encoder.parameters():
    param.requires_grad = False

# ========== FEATURE EXTRACTION ==========
def extract_features(csv_path, out_dir):
    print(f"\n Processing: {csv_path}")
    df = pd.read_csv(csv_path)
    assert "Absolute Path" in df.columns, "Missing 'Absolute Path' column!"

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

    print(f" Done: {saved} saved | ❗ {failed} failed → {out_dir}")

# ========== RUN FOR EACH SPLIT ==========
for name, csv_file in DATASETS.items():
    csv_path = os.path.join(CSV_ROOT, csv_file)
    out_dir = os.path.join(OUTPUT_ROOT, name)
    extract_features(csv_path, out_dir)

print(f"\n All BYOL features saved in: {OUTPUT_ROOT}")

