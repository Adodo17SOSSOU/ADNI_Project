import pandas as pd
import os

# Directory and file paths
csv_dir = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split"
files = ["train_metadata.csv", "test_cn.csv", "test_ad.csv"]
output_file = os.path.join(csv_dir, "merged_metadata.csv")

# Track row counts
total_rows_expected = 0
df_list = []

for fname in files:
    path = os.path.join(csv_dir, fname)
    df = pd.read_csv(path)
    df_list.append(df)
    row_count = len(df)
    total_rows_expected += row_count
    print(f"{fname}: {row_count} rows")

# Merge
merged_df = pd.concat(df_list, ignore_index=True)
merged_rows = len(merged_df)

# Check before saving
print(f"\nTotal expected rows: {total_rows_expected}")
print(f"Total merged rows:   {merged_rows}")

if merged_rows == total_rows_expected:
    merged_df.to_csv(output_file, index=False)
    print(f"\n Merged CSV saved to: {output_file}")
else:
    print("\n Row count mismatch! Merge aborted.")
