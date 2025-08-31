import os
import pandas as pd

# ========== CONFIG ==========
csv_dir = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split"
csv_files = {
    "train": "train_metadata.csv",
    "test_cn": "test_cn.csv",
    "test_ad": "test_ad.csv"
}
required_columns = {"Subject ID", "Image ID", "Age", "Research Group", "Absolute Path"}
valid_groups = {"CN", "AD"}

# ========== VALIDATION & LOADING ==========
dfs = {}
subjects_by_split = {}

for split_name, filename in csv_files.items():
    path = os.path.join(csv_dir, filename)
    print(f"\n Validating: {filename}")

    # 1. File existence
    if not os.path.exists(path):
        print(f" File not found: {path}")
        continue

    # 2. Load CSV
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f" Could not read CSV: {e}")
        continue

    # 3. Column check
    missing = required_columns - set(df.columns)
    if missing:
        print(f" Missing columns: {missing}")
        continue
    print(" Columns present.")

    # 4. Group check
    groups = set(df["Research Group"].dropna().unique())
    bad_groups = groups - valid_groups
    if bad_groups:
        print(f" Invalid groups: {bad_groups}")
    else:
        print(f" Group labels: {groups}")

    # 5. Split-specific logic
    if split_name == "train" and groups != {"CN"}:
        print(" Train must contain only CN")
    elif split_name == "test_ad" and groups != {"AD"}:
        print(" Test AD must contain only AD")

    # 6. Path existence
    bad_paths = df[~df["Absolute Path"].apply(lambda p: os.path.exists(p) and p.endswith(".npy"))]
    if not bad_paths.empty:
        print(f" {len(bad_paths)} invalid paths. Examples:")
        print(bad_paths[["Subject ID", "Image ID", "Absolute Path"]].head(3))
    else:
        print(" All .npy paths valid.")

    # 7. Image ID numeric
    if not df["Image ID"].apply(lambda x: str(x).isdigit()).all():
        print(" Non-numeric Image IDs detected.")
    else:
        print(" Image IDs are numeric.")

    # Save for overlap checks
    dfs[split_name] = df
    subjects_by_split[split_name] = set(df["Subject ID"].unique())

# ========== OVERLAP CHECK ==========
print("\n Checking for subject overlaps...")

train_subj = subjects_by_split.get("train", set())
test_cn_subj = subjects_by_split.get("test_cn", set())
test_ad_subj = subjects_by_split.get("test_ad", set())

def check_overlap(set1, set2, name1, name2):
    overlap = set1 & set2
    if overlap:
        print(f" Overlap between {name1} and {name2}: {sorted(list(overlap))[:5]}... ({len(overlap)} total)")
    else:
        print(f" No overlap: {name1} vs. {name2}")

check_overlap(train_subj, test_cn_subj, "train", "test_cn")
check_overlap(train_subj, test_ad_subj, "train", "test_ad")
check_overlap(test_cn_subj, test_ad_subj, "test_cn", "test_ad")

print("\n Validation complete.")

