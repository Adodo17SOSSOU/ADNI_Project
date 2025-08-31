import pandas as pd
import matplotlib.pyplot as plt
import os

# ========== CONFIG ==========
RESULTS_DIR = "tracked_results_feature"
LOSS_FILE = os.path.join(RESULTS_DIR, "loss.csv")
TEST_FILE = os.path.join(RESULTS_DIR, "test_mae.csv")
OUT_FIG = "feature_tracking_plot.png"

# ========== LOAD ==========
train_df = pd.read_csv(LOSS_FILE)
test_df = pd.read_csv(TEST_FILE)
epochs = train_df["epoch"]

# ========== PLOT ==========
plt.figure(figsize=(10, 6))
plt.plot(epochs, train_df["train_mae"], label="Train MAE", linewidth=2)
plt.plot(epochs, test_df["mae_test_cn"], label="Test CN MAE", linestyle="--")
plt.plot(epochs, test_df["mae_test_ad"], label="Test AD MAE", linestyle="--")

plt.title("MAE Tracking - Feature-based Model")
plt.xlabel("Epoch")
plt.ylabel("MAE (Mean Absolute Error)")
plt.legend()
plt.grid(True)
plt.tight_layout()

# ========== SAVE ==========
plt.savefig(OUT_FIG)
print(f" Plot saved to: {OUT_FIG}")
plt.show()

