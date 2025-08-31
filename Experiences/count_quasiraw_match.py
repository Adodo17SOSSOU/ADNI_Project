import os
import pandas as pd

# Step 1: List all .nii.gz files in the folder
preproc_dir = "/tsi/medical/SSL-Brain/ADNI-Carlo/Preprocessing/quasiraw_outputs"
nii_files = [f for f in os.listdir(preproc_dir) if f.endswith(".nii.gz")]

# Step 2: Extract Image_IDs (strip "I" and isolate the number before "_")
image_ids_from_files = {f[1:].split("_")[0] for f in nii_files}

# Step 3: Load metadata CSV
metadata_path = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/metadata_CN_AD_absolute.csv"
df = pd.read_csv(metadata_path)

# Step 4: Extract Image ID column from metadata
metadata_ids = set(df["Image ID"].astype(str))

# Step 5: Compare and count matches
matching_ids = image_ids_from_files & metadata_ids
print(f"Found {len(matching_ids)} matching image IDs out of {len(image_ids_from_files)} files.")
