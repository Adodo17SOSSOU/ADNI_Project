import os
import pandas as pd
import numpy as np
from collections import defaultdict

# ======= CONFIG =======
CSV_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split"
FEATURES_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/features"

DATASETS = {
    "train": "train_metadata.csv",
    "test_cn": "test_cn.csv",
    "test_ad": "test_ad.csv"
}

EXPECTED_GROUPS = {
    "train": {"CN"},
    "test_cn": {"CN"},
    "test_ad": {"AD"}
}

print("🔎 Checking expected vs actual features per split...\n")
subject_ids = defaultdict(set)

for name, csv_file in DATASETS.items():
    print(f"📂 {name}:")

    # Load CSV
    csv_path = os.path.join(CSV_ROOT, csv_file)
    df = pd.read_csv(csv_path)

    # Group validation
    unique_groups = set(df["Research Group"].unique())
    expected = EXPECTED_GROUPS[name]
    if unique_groups != expected:
        print(f"  ❌ Unexpected group(s): {unique_groups}, expected: {expected}")
    else:
        print(f"  ✅ Group OK: {unique_groups}")

    # Path validation
    missing = 0
    bad_shape = 0
    feature_dir = os.path.join(FEATURES_ROOT, name)

    for _, row in df.iterrows():
        sid = row["Subject ID"].replace("/", "_")
        image_id = str(row["Image ID"])
        feat_path = os.path.join(feature_dir, f"{sid}_{image_id}_feat.npy")

        subject_ids[name].add(sid)

        if not os.path.exists(feat_path):
            print(f"    ⛔ Missing feature: {feat_path}")
            missing += 1
        else:
            try:
                feat = np.load(feat_path)
                if feat.ndim != 1:
                    print(f"    ⚠️  Bad shape in {feat_path}: {feat.shape}")
                    bad_shape += 1
            except Exception as e:
                print(f"    ❌ Error reading {feat_path}: {e}")
                bad_shape += 1

    expected_total = len(df)
    actual_total = len([f for f in os.listdir(feature_dir) if f.endswith(".npy")])
    print(f"  📈 Expected: {expected_total} | Found: {actual_total} | Missing: {missing} | Bad shape: {bad_shape}\n")

# ======= SUBJECT OVERLAP CHECK =======
print("🔄 Checking subject overlap...\n")
splits = list(subject_ids.keys())
for i in range(len(splits)):
    for j in range(i + 1, len(splits)):
        s1, s2 = splits[i], splits[j]
        overlap = subject_ids[s1].intersection(subject_ids[s2])
        if overlap:
            print(f"  ❌ Overlap between {s1} and {s2}: {len(overlap)} subjects")
        else:
            print(f"  ✅ No overlap between {s1} and {s2}")

print("\n✅ Validation complete.")

