import os
import pandas as pd
import matplotlib.pyplot as plt

# Base directory where all experiment folders are stored
BASE_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/grid_results_mlp"

# Loop through each experiment
for exp_name in os.listdir(BASE_DIR):
    exp_path = os.path.join(BASE_DIR, exp_name)
    metrics_path = os.path.join(exp_path, "metrics.csv")

    if not os.path.exists(metrics_path):
        continue

    df = pd.read_csv(metrics_path)

    # Create a new figure for this experiment
    plt.figure(figsize=(10, 6))
    plt.plot(df["epoch"], df["train_mae"], label="Train MAE", linewidth=2)
    plt.plot(df["epoch"], df["test_cn_mae"], label="Test CN MAE", linewidth=2)
    plt.plot(df["epoch"], df["test_ad_mae"], label="Test AD MAE", linewidth=2)

    plt.title(f"MAE Curves - {exp_name}")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Save the figure in the experiment directory
    fig_path = os.path.join(exp_path, "mae_curves.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()

    print(f" Saved: {fig_path}")
