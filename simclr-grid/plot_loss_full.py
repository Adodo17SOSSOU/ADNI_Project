import os
import json
import matplotlib.pyplot as plt

log_base = "logs"
batch_sizes = [4, 8, 16]
temperatures = [0.05, 0.2, 0.3, 0.7]
num_epochs = 100

# Style maps
color_map = {
    0.05: 'tab:blue',
    0.2: 'tab:orange',
    0.3: 'tab:green',
    0.7: 'tab:red'
}
linestyle_map = {
    4: '-',
    8: '--',
    16: '-.'
}

# Plot loss curves
plt.figure(figsize=(10, 6))
for bs in batch_sizes:
    for temp in temperatures:
        log_dir = f"{log_base}/grid_bs{bs}_temp{temp}"
        losses, epochs = [], []
        for epoch in range(num_epochs):
            log_path = os.path.join(log_dir, f"log_epoch_{epoch}.json")
            if os.path.exists(log_path):
                with open(log_path, 'r') as f:
                    data = json.load(f)
                    if 'loss' in data:
                        epochs.append(epoch)
                        losses.append(data['loss'])
        if losses:
            label = f"bs={bs}, temp={temp}"
            plt.plot(epochs, losses,
                     label=label,
                     color=color_map[temp],
                     linestyle=linestyle_map[bs])

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("SimCLR Training Loss (bs & temp variations)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("full_loss_grid.png")
print("Saved: full_loss_grid.png")

# Plot LR curves
plt.figure(figsize=(10, 6))
for bs in batch_sizes:
    for temp in temperatures:
        log_dir = f"{log_base}/grid_bs{bs}_temp{temp}"
        lrs, epochs = [], []
        for epoch in range(num_epochs):
            log_path = os.path.join(log_dir, f"log_epoch_{epoch}.json")
            if os.path.exists(log_path):
                with open(log_path, 'r') as f:
                    data = json.load(f)
                    if 'lr' in data:
                        epochs.append(epoch)
                        lrs.append(data['lr'])
        if lrs:
            label = f"bs={bs}, temp={temp}"
            plt.plot(epochs, lrs,
                     label=label,
                     color=color_map[temp],
                     linestyle=linestyle_map[bs])

plt.xlabel("Epoch")
plt.ylabel("Learning Rate")
plt.title("SimCLR LR Schedules (bs & temp)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("full_lr_grid.png")
print("Saved: full_lr_grid.png")

