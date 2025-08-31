import os
import pandas as pd
import matplotlib.pyplot as plt

# ===== Paths =====
BASE_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Classification"
RESULTS_DIR = os.path.join(BASE_DIR, "results_classification")
CSV_PATH = os.path.join(RESULTS_DIR, "metrics_e2e_classification.csv")

# ===== Load CSV =====
df = pd.read_csv(CSV_PATH)

# Ensure numeric conversion (in case of string formatting)
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="ignore")

# ===== Plot ROC AUC over epochs =====
plt.figure(figsize=(10, 6))
plt.plot(df['epoch'], df['roc_auc'], marker='o', label="ROC AUC")
plt.xlabel("Epoch")
plt.ylabel("ROC AUC")
plt.title("ROC AUC over Epochs")
plt.grid(True)
plt.legend()
roc_curve_path = os.path.join(RESULTS_DIR, "roc_auc_over_epochs.png")
plt.savefig(roc_curve_path, dpi=300)
plt.close()

# ===== Plot F1-score over epochs =====
plt.figure(figsize=(10, 6))
plt.plot(df['epoch'], df['f1_score'], marker='o', color='orange', label="F1-score")
plt.xlabel("Epoch")
plt.ylabel("F1-score")
plt.title("F1-score over Epochs")
plt.grid(True)
plt.legend()
f1_curve_path = os.path.join(RESULTS_DIR, "f1_score_over_epochs.png")
plt.savefig(f1_curve_path, dpi=300)
plt.close()

print(f" Plots saved:\n{roc_curve_path}\n{f1_curve_path}")

