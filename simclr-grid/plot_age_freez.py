import os
import pandas as pd
import matplotlib.pyplot as plt

# === CONFIG ===
RESULTS_DIR = "/tsi/medical/SSL-Brain/simclr-grid/results_adni_run"  # First experiment
LOSS_CSV = os.path.join(RESULTS_DIR, "train_loss.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "summary.csv")
PLOT_DIR = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# === Load data ===
loss_df = pd.read_csv(LOSS_CSV)
summary_df = pd.read_csv(SUMMARY_CSV).iloc[0]

# === Plot Training Loss Curve ===
plt.figure(figsize=(8, 5))
plt.plot(loss_df["epoch"], loss_df["loss"], marker='o')
plt.title("Training Loss (Frozen Encoder + MLP)")
plt.xlabel("Epoch")
plt.ylabel("MAE Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "training_loss_lin.png"))
plt.close()

# === Plot MAE Results (Test CN vs AD) ===
plt.figure(figsize=(5, 5))
maes = [summary_df["mae_test_cn"], summary_df["mae_test_ad"]]
labels = ["Test CN", "Test AD"]

plt.bar(labels, maes, color=["lightgreen", "orange"])
plt.title("MAE (Frozen Encoder + MLP)")
plt.ylabel("Mean Absolute Error")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "mae_comparison_lin.png"))
plt.close()

print(f" Plots saved in: {PLOT_DIR}")
