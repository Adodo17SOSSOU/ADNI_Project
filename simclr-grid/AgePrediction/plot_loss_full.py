import pandas as pd
import matplotlib.pyplot as plt
import os
import glob

# Define paths to the result directories
base_dirs = {
    #"Feature-based": "grid_results_feature",
    "End-to-End": "grid_results_e2e"
}

# Collect all loss.csv files and plot
plt.figure(figsize=(10, 6))

for label, base_dir in base_dirs.items():
    pattern = os.path.join(base_dir, "*", "loss.csv")
    for path in glob.glob(pattern):
        df = pd.read_csv(path)
        config_name = os.path.basename(os.path.dirname(path))
        plt.plot(df["epoch"], df["loss"], label=f"{label} - {config_name}")

plt.xlabel("Epoch")
plt.ylabel("Training Loss (MAE)")
plt.title("Loss Curves - All Grid Search Configurations")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.grid(True)
plt_path = "full_loss_grid_plot.png"
plt.savefig(plt_path)
plt.show()

plt_path
