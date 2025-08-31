import pandas as pd
from sklearn.model_selection import train_test_split
import os

# === Paths ===
input_csv = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split_quasiraw/quasiraw_metadata_long.csv"
output_dir = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split_quasiraw"
os.makedirs(output_dir, exist_ok=True)

# === Load metadata ===
df = pd.read_csv(input_csv)

# === Separate groups ===
df_cn = df[df["Research Group"] == "CN"].copy()
df_ad = df[df["Research Group"] == "AD"].copy()

# === Unique subject split for CN ===
cn_subjects = df_cn["Subject ID"].unique()
train_subj, test_subj = train_test_split(cn_subjects, test_size=0.2, random_state=42)

# === Assign entries ===
df_train = df_cn[df_cn["Subject ID"].isin(train_subj)].copy()
df_test_cn = df_cn[df_cn["Subject ID"].isin(test_subj)].copy()
df_test_ad = df_ad.copy()

# === Save to files ===
df_train.to_csv(os.path.join(output_dir, "train_metadata_long.csv"), index=False)
df_test_cn.to_csv(os.path.join(output_dir, "test_cn_long.csv"), index=False)
df_test_ad.to_csv(os.path.join(output_dir, "test_ad_long.csv"), index=False)

# === Summary ===
print(f" CN subjects: {len(cn_subjects)} total")
print(f" Train CN subjects: {len(train_subj)} → {len(df_train)} scans")
print(f" Test CN subjects:  {len(test_subj)} → {len(df_test_cn)} scans")
print(f" Test AD subjects:               → {len(df_test_ad)} scans")

