import os
import pandas as pd

# ======== CONFIG =========
BASE_DIRS = {
    #"features": "grid_results_feature",      # Folder for MLP-on-features experiments
    "end2end": "grid_results_e2e"            # Folder for end-to-end experiments
}

OUTPUT_PATH = "all_grid_summaries.csv"       # Combined output CSV

# ======== LOAD & COMBINE =========
all_records = []

for exp_type, base_dir in BASE_DIRS.items():
    if not os.path.exists(base_dir):
        print(f"  Directory not found: {base_dir}")
        continue

    for subdir in sorted(os.listdir(base_dir)):
        summary_path = os.path.join(base_dir, subdir, "summary.csv")
        if os.path.exists(summary_path):
            summary = pd.read_csv(summary_path)
            summary["run_name"] = subdir
            summary["experiment"] = exp_type
            all_records.append(summary)
        else:
            print(f"  Missing summary: {summary_path}")

# ======== SAVE =========
if all_records:
    full_df = pd.concat(all_records, ignore_index=True)
    full_df.to_csv(OUTPUT_PATH, index=False)
    print(f" Combined summary saved to: {OUTPUT_PATH}")
else:
    print(" No summaries found.")
