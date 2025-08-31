import numpy as np
import os

feat_path = "/tsi/medical/SSL-Brain/ADNI-Carlo/features/train/002_S_0295_feat.npy"
feat = np.load(feat_path)

print("Shape:", feat.shape)
print("Type:", feat.dtype)
print("First 10 values:", feat[:10])

