import os
import pandas as pd

# ========== CONFIG ==========
CSV_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split"
SAVE_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split_unique"
os.makedirs(SAVE_DIR, exist_ok=True)

files = {
    "train_metadata.csv": "train_metadata_unique.csv",
    "test_cn.csv": "test_cn_unique.csv",
    "test_ad.csv": "test_ad_unique.csv"
}

# ========== ONE SCAN PER SUBJECT ==========
def filter_one_scan(df):
    return df.groupby("Subject ID").first().reset_index()

for fname_in, fname_out in files.items():
    path_in = os.path.join(CSV_ROOT, fname_in)
    path_out = os.path.join(SAVE_DIR, fname_out)

    df = pd.read_csv(path_in)
    print(f"\n🔹 Original {fname_in}: {len(df)} samples, {df['Subject ID'].nunique()} unique subjects")

    df_unique = filter_one_scan(df)
    df_unique.to_csv(path_out, index=False)

    print(f" Saved {fname_out} → {len(df_unique)} samples\n")

# ========== VERIFICATION ==========
print(" Verification Summary:")
for fname_out in files.values():
    df = pd.read_csv(os.path.join(SAVE_DIR, fname_out))
    unique_subjects = df['Subject ID'].nunique()
    total_rows = len(df)
    assert unique_subjects == total_rows, f" Found duplicates in {fname_out}"
    print(f" {fname_out}: {total_rows} rows, {unique_subjects} unique subjects")
