import os
import pandas as pd

# Absolute path to your grid search results with epochs
GRID_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/grid_features_quasiraw_epochs"
output_tex = os.path.join(GRID_DIR, "grid_results_sorted.tex")

rows = []

# Scan through all folders in the grid directory
for folder in sorted(os.listdir(GRID_DIR)):
    summary_path = os.path.join(GRID_DIR, folder, "summary.csv")
    if os.path.exists(summary_path):
        df = pd.read_csv(summary_path)

        lr = df['lr'].iloc[0]
        wd = df['weight_decay'].iloc[0]
        bs = int(df['batch_size'].iloc[0])
        ep = int(df['epochs'].iloc[0])
        mae_cn = df['final_test_cn_mae'].iloc[0]
        mae_ad = df['final_test_ad_mae'].iloc[0]
        
        # Config name using underscores and epoch info
        config_name = f"lr{lr:.4f}\\_wd{wd:.4f}\\_bs{bs}\\_ep{ep}"
        
        rows.append([config_name, lr, wd, bs, ep, mae_cn, mae_ad])

# Create DataFrame
df_all = pd.DataFrame(rows, columns=["Config", "LR", "Weight Decay", "Batch Size", "Epochs", "MAE CN", "MAE AD"])

# Sort by MAE CN ascending
df_all = df_all.sort_values(by="MAE CN", ascending=True)

# Format for LaTeX
latex_df = df_all.copy()
latex_df["LR"] = latex_df["LR"].apply(lambda x: f"${x:.1e}$")
latex_df["Weight Decay"] = latex_df["Weight Decay"].apply(lambda x: f"${x:.1e}$")
latex_df["MAE CN"] = latex_df["MAE CN"].apply(lambda x: f"{x:.2f}")
latex_df["MAE AD"] = latex_df["MAE AD"].apply(lambda x: f"{x:.2f}")

latex_table = latex_df.to_latex(index=False, escape=False, column_format="lcccccc")
latex_table = (
    "\\begin{table}[h]\n"
    "\\centering\n"
    "\\caption{Grid search results with varying epochs, sorted by MAE CN.}\n"
    "\\label{tab:grid-search-quasiraw-epochs}\n"
    + latex_table +
    "\\end{table}"
)

# Save to file
with open(output_tex, "w") as f:
    f.write(latex_table)

print(f" LaTeX table saved to: {output_tex}")
