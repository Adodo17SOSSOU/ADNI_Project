import pandas as pd
import os

# Original CSVs and output destination
csv_dir = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split"
old_prefix = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/adni-preprocessed"
new_prefix = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/adni-preprocessed-clean"

files = ["train_metadata.csv", "test_cn.csv", "test_ad.csv"]

for fname in files:
    path = os.path.join(csv_dir, fname)
    df = pd.read_csv(path)

    if 'Absolute Path' in df.columns:
        df['Absolute Path'] = df['Absolute Path'].str.replace(old_prefix, new_prefix, regex=False)
        df.to_csv(path, index=False)
        print(f" Updated: {fname}")
    else:
        print(f"  Skipped {fname} (no 'Absolute Path' column)")

