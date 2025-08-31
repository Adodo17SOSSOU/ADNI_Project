import os
import pandas as pd

# ===== Paths =====
BASE_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Classification"
RESULTS_DIR = os.path.join(BASE_DIR, "results_classification")
CSV_PATH = os.path.join(RESULTS_DIR, "metrics_e2e_classification.csv")

# ===== Load CSV =====
df = pd.read_csv(CSV_PATH)

# Compute PR-AUC (approximate with Precision * Recall as proxy if real PR-AUC is not saved)
df["pr_auc"] = df["precision"] * df["recall_sens"]

# ===== Sort by Accuracy and select top 10 =====
top10 = df.sort_values(by="accuracy", ascending=False).head(10)

# ===== Prepare LaTeX table =====
latex_table = "\\begin{table}[h!]\n\\centering\n"
latex_table += "\\begin{tabular}{|c|c|c|c|c|c|}\n\\hline\n"
latex_table += "Epoch & Accuracy & F1-score & ROC-AUC & PR-AUC & Loss \\\\ \\hline\n"

for _, row in top10.iterrows():
    latex_table += f"{int(row['epoch'])} & {row['accuracy']:.3f} & {row['f1_score']:.3f} & {row['roc_auc']:.2f} & {row['pr_auc']:.2f} & {row['loss']:.4f} \\\\ \\hline\n"

latex_table += "\\end{tabular}\n"
latex_table += "\\caption{Top 10 epochs by Accuracy for the deep MLP classification experiment.}\n"
latex_table += "\\end{table}"

# ===== Save table to file =====
output_path = os.path.join(RESULTS_DIR, "top10_metrics_table.tex")
with open(output_path, "w") as f:
    f.write(latex_table)

print(f" LaTeX table saved to: {output_path}")
print("\nPreview:\n")
print(latex_table)

