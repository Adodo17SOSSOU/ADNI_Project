import os
import pandas as pd

BASE_RESULTS_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/grid_features_quasiraw_deep_epochs"

rows = []

# Iterate over all grid search folders
for config in os.listdir(BASE_RESULTS_DIR):
    summary_path = os.path.join(BASE_RESULTS_DIR, config, "summary.csv")
    if os.path.exists(summary_path):
        df = pd.read_csv(summary_path)
        row = df.iloc[0]
        rows.append([
            row["lr"], row["weight_decay"], row["batch_size"], row["epochs"],
            row["final_train_mae"], row["final_test_cn_mae"], row["final_test_ad_mae"]
        ])

df_all = pd.DataFrame(rows, columns=[
    "LR", "WD", "BS", "Epochs", "Train MAE", "CN MAE", "AD MAE"
])

# ✅ Sort by CN MAE ascending
df_all = df_all.sort_values(by="CN MAE", ascending=True).reset_index(drop=True)

# Save combined CSV
df_all.to_csv(os.path.join(BASE_RESULTS_DIR, "all_results.csv"), index=False)

# Create LaTeX table
latex_table = r"""
\begin{table}[h!]
\centering
\begin{tabular}{ccccccc}
\hline
LR & WD & BS & Epochs & Train MAE & CN MAE & AD MAE \\
\hline
""" + "\n".join(
    f"{lr} & {wd} & {bs} & {ep} & {tr:.2f} & {cn:.2f} & {ad:.2f} \\\\"
    for lr, wd, bs, ep, tr, cn, ad in df_all.values
) + r"""
\\hline
\end{tabular}
\caption{Grid search results for deep MLP on age prediction, sorted by CN MAE.}
\end{table}
"""

# Save LaTeX table
with open(os.path.join(BASE_RESULTS_DIR, "summary.tex"), "w") as f:
    f.write(latex_table)

print(f"LaTeX table saved to {os.path.join(BASE_RESULTS_DIR, 'summary.tex')}")
print(f"Sorted results saved to {os.path.join(BASE_RESULTS_DIR, 'all_results.csv')}")
