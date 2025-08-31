import os
import numpy as np

def check_npy_shapes(root_dir):
    print(f"📂 Checking directory: {root_dir}")
    for root, _, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".npy"):
                path = os.path.join(root, file)
                try:
                    data = np.load(path)
                    print(f"{path} --> shape: {data.shape}")
                except Exception as e:
                    print(f"⚠️ Failed to load {path}: {e}")

# Check both directories
#check_npy_shapes("/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/adni-preprocessed")
check_npy_shapes("/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/adni-preprocessed-clean")

