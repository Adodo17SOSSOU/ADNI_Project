import re
import matplotlib.pyplot as plt

# Path to output log file
log_file = "logs/tracking.out"

# Lists to store parsed values
epochs, train_mae, cn_mae, ad_mae = [], [], [], []

# Pattern to match lines like: Epoch 1/100 → Train MAE: 70.20, CN: 66.88, AD: 67.94
pattern = re.compile(
    r"Epoch\s+(\d+)/\d+\s+→\s+Train MAE:\s+([\d.]+),\s+CN:\s+([\d.]+),\s+AD:\s+([\d.]+)"
)

# Read and parse the file
with open(log_file, "r") as f:
    for line in f:
        match = pattern.search(line)
        if match:
            epochs.append(int(match.group(1)))
            train_mae.append(float(match.group(2)))
            cn_mae.append(float(match.group(3)))
            ad_mae.append(float(match.group(4)))

# Plot
plt.figure(figsize=(10, 6))
plt.plot(epochs, train_mae, label="Train MAE")
plt.plot(epochs, cn_mae, label="Test CN MAE")
plt.plot(epochs, ad_mae, label="Test AD MAE")
plt.xlabel("Epoch")
plt.ylabel("MAE")
plt.title("MAE Curves: Train vs Test (CN & AD)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("mae_tracking_plot.png")
plt.show()
