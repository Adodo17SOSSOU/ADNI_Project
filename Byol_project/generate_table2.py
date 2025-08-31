import pandas as pd
import os

# Paths
RESULTS_DIR = "grid_age_deep_quasiraw"
OUTPUT_TEX = os.path.join(RESULTS_DIR, "summary_table.tex")

# Load results
df = pd.read_csv(os.path.join(RESULTS_DIR, "grid_results.csv"))

# Sort by CN MAE ascending
df = df.sort_values(by="mae_cn")

# Build LaTeX table with epochs column
latex_lines = [
    r"\begin{table}[h!]",
    r"\centering",
    r"\caption{Exp2: Grid search results for age prediction task with epochs, sorted by CN MAE.}",
    r"\label{tab:grid-search-results-age}",
    r"\begin{tabular}{cccccc}",
    r"\toprule",
    r"LR & WD & BS & Epochs & CN MAE & AD MAE \\",
    r"\midrule"
]

for _, row in df.iterrows():
    lr = float(row["lr"])
    wd = float(row["weight_decay"])
    bs = int(row["batch_size"])
    epochs = int(row["epochs"])
    mae_cn = float(row["mae_cn"])
    mae_ad = float(row["mae_ad"])
    
    latex_lines.append(
        f"${lr:.1e}$ & ${wd:.1e}$ & {bs} & {epochs} & {mae_cn:.2f} & {mae_ad:.2f} \\\\"
    )

latex_lines += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table}"
]

# Save LaTeX table to file
with open(OUTPUT_TEX, "w") as f:
    f.write("\n".join(latex_lines))

print(f"LaTeX table saved to {OUTPUT_TEX}")

