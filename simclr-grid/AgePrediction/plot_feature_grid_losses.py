import os
import pandas as pd
import matplotlib.pyplot as plt

# ========== CONFIG ==========
FEATURE_RESULTS_DIR = "grid_results_feature"
out_fig = "full_loss_grid_plot_feature.png"

# ========== PLOTTING ==========
plt.figure(figsize=(10, 6))

for run_name in sorted(os.listdir(FEATURE_RESULTS_DIR)):
    run_path = os.path.join(FEATURE_RESULTS_DIR, run_name)
    loss_file = os.path.join(run_path, "train_loss.csv")
    summary_file = os.path.join(run_path, "summary.csv")

    if os.path.exists(loss_file) and os.path.exists(summary_file):
        loss_df = pd.read_csv(loss_file)
        summary_df = pd.read_csv(summary_file)

        # Use only the available fields (batch_size, lr, hidden_dim)
        config = summary_df.iloc[0]
        label = (
            f"Feature - bs{int(config['batch_size'])}_"
            f"lr{config['lr']}_h{int(config['hidden_dim'])}"
        )

        plt.plot(loss_df["epoch"], loss_df["loss"], label=label)

plt.xlabel("Epoch")
plt.ylabel("Training Loss (MAE)")
plt.title("Loss Curves - Feature-Based Grid Configurations")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(out_fig)
print(f" Saved plot to: {out_fig}")
plt.show()

