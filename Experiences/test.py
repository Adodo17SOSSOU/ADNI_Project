import os
import numpy as np

FEATURE_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/features/train"  # adjust as needed
files = [f for f in os.listdir(FEATURE_DIR) if f.endswith(".npy")]

means, stds = [], []

for f in files:
    path = os.path.join(FEATURE_DIR, f)
    feat = np.load(path)
    means.append(np.mean(feat))
    stds.append(np.std(feat))

print(f"🔍 Feature Stats Across {len(files)} Files:")
print(f" Mean (average): {np.mean(means):.4f}")
print(f" Std Dev (average): {np.mean(stds):.4f}")
print(f" Mean Range: [{np.min(means):.4f}, {np.max(means):.4f}]")
print(f" Std Range:  [{np.min(stds):.4f}, {np.max(stds):.4f}]")
