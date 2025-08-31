import os
import pandas as pd

BASE_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/grid_results_mlp"
summaries = []

for config in sorted(os.listdir(BASE_DIR)):
    config_dir = os.path.join(BASE_DIR, config)
    summary_path = os.path.join(config_dir, "summary.csv")
    if os.path.exists(summary_path):
        df = pd.read_csv(summary_path)
        df["config"] = config
        summaries.append(df)

all_results = pd.concat(summaries, ignore_index=True)

# Optional: sort by CN or AD MAE
all_results = all_results.sort_values("final_test_cn_mae")

# Format columns for LaTeX
all_results["lr"] = all_results["lr"].apply(lambda x: f"{x:.1e}")
all_results["weight_decay"] = all_results["weight_decay"].apply(lambda x: f"{x:.1e}")
all_results["final_test_cn_mae"] = all_results["final_test_cn_mae"].apply(lambda x: f"{x:.2f}")
all_results["final_test_ad_mae"] = all_results["final_test_ad_mae"].apply(lambda x: f"{x:.2f}")

# Build LaTeX table rows
rows = []
for _, row in all_results.iterrows():
    line = f"{row['config']} & {row['lr']} & {row['weight_decay']} & {int(row['batch_size'])} & {row['final_test_cn_mae']} & {row['final_test_ad_mae']} \\\\"
    rows.append(line)

# Final LaTeX table
latex_table = r"""\begin{table}[h]
\centering
\caption{Grid search results for MLP model using extracted features.}
\label{tab:grid-search-results-mlp}
\begin{tabular}{lccccc}
\toprule
Config & LR & Weight Decay & Batch Size & MAE CN & MAE AD \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""

print(latex_table)
