import os
import pandas as pd

base_dir = "grid_age_e2e"
rows = []

for subdir in os.listdir(base_dir):
    summary_file = os.path.join(base_dir, subdir, "summary.csv")
    if os.path.isfile(summary_file):
        try:
            df = pd.read_csv(summary_file)
            row = df.iloc[0]
            bs = int(row["batch_size"])
            lr = float(row["lr"])
            wd = float(row["weight_decay"])
            mae_cn = float(row["mae_test_cn"])
            mae_ad = float(row["mae_test_ad"])
            config_name = subdir
            rows.append((config_name, lr, wd, bs, mae_cn, mae_ad))
        except Exception as e:
            print(f"Error in {summary_file}: {e}")

# Sort results for readability
rows.sort()

# Begin LaTeX table
print(r"\begin{table}[h]")
print(r"\centering")
print(r"\caption{Exp1: Grid search results for BYOL model using extracted features.}")
print(r"\label{tab:grid-search-results-byol}")
print(r"\begin{tabular}{lccccc}")
print(r"\toprule")
print(r"Config & LR & Weight Decay & Batch Size & MAE CN & MAE AD \\")
print(r"\midrule")

# Table rows
for config, lr, wd, bs, mae_cn, mae_ad in rows:
    lr_sci = f"${lr:.1e}$"
    wd_sci = f"${wd:.1e}$"
    print(f"{config} & {lr_sci} & {wd_sci} & {bs} & {mae_cn:.2f} & {mae_ad:.2f} \\\\")

# End LaTeX table
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\end{table}")

