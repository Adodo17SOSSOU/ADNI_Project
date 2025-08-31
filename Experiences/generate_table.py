import os
import pandas as pd

ROOT_DIR = r"/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/grid_e2e_deep_quasiraw"

# Gather all summary.csv files
all_results = []
for subdir in os.listdir(ROOT_DIR):
    summary_path = os.path.join(ROOT_DIR, subdir, "summary.csv")
    if os.path.isfile(summary_path):
        df = pd.read_csv(summary_path)
        df["Config"] = subdir  # folder name
        all_results.append(df)

# Combine all results
df = pd.concat(all_results, ignore_index=True)

# Sort by MAE CN ascending
df = df.sort_values(by="mae_test_cn", ascending=True)

# Format for LaTeX
df["LR"] = df["lr"].apply(lambda x: f"${x:.1e}$")
df["Weight Decay"] = df["weight_decay"].apply(lambda x: f"${x:.1e}$")
df["Batch Size"] = df["batch_size"].astype(int)
df["MAE CN"] = df["mae_test_cn"].round(2)
df["MAE AD"] = df["mae_test_ad"].round(2)

# Keep only desired columns
latex_df = df[["Config", "LR", "Weight Decay", "Batch Size", "MAE CN", "MAE AD"]]

# Convert to LaTeX table
latex_table = latex_df.to_latex(index=False, escape=False)

with open(os.path.join(ROOT_DIR, "grid_results_latex.tex"), "w") as f:
    f.write("\\begin{table}[h]\n"
            "\\centering\n"
            "\\caption{Grid search results for end-to-end model on quasiraw data, sorted by MAE CN.}\n"
            "\\label{tab:grid-search-e2e-quasiraw}\n"
            + latex_table +
            "\\end{table}")

print(" LaTeX table saved!")

