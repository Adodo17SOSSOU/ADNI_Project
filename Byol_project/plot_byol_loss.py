import os
import json
import matplotlib.pyplot as plt

def load_losses_from_folder(log_dir):
    log_files = sorted([
        f for f in os.listdir(log_dir)
        if f.startswith("log_epoch") and f.endswith(".json")
    ], key=lambda x: int(x.split('_')[-1].split('.')[0]))

    epochs, losses = [], []
    for file in log_files:
        with open(os.path.join(log_dir, file), 'r') as f:
            data = json.load(f)
            epochs.append(data["epoch"])
            losses.append(data["loss"])
    return epochs, losses

def plot_all_byol_runs(logs_root="logs", save_path="byol_loss_plot.png"):
    plt.figure(figsize=(10, 6))
    subfolders = sorted([f for f in os.listdir(logs_root) if f.startswith("byol_")])

    for sub in subfolders:
        log_dir = os.path.join(logs_root, sub)
        try:
            epochs, losses = load_losses_from_folder(log_dir)
            plt.plot(epochs, losses, marker='', label=sub)
        except Exception as e:
            print(f"Skipping {sub} due to error: {e}")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("BYOL Training Loss per Epoch")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f" Saved loss plot to: {save_path}")

if __name__ == "__main__":
    plot_all_byol_runs()
