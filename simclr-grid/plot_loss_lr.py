import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Configurations to compare
configs = [
    ("grid_bs4_temp0.1", "bs4, temp=0.1"),
    ("grid_bs4_temp0.5", "bs4, temp=0.5"),
    ("grid_bs8_temp0.1", "bs8, temp=0.1"),
    ("grid_bs8_temp0.5", "bs8, temp=0.5"),
]

base_log_dir = "logs"
num_epochs = 100

# Prepare plot
plt.figure(figsize=(10, 6))
for folder, label in configs:
    loss_values = []
    epochs = []
    for epoch in range(num_epochs):
        log_path = os.path.join(base_log_dir, folder, f"log_epoch_{epoch}.json")
        if os.path.exists(log_path):
            with open(log_path, "r") as f:
                data = json.load(f)
                loss = data.get("loss")
                if loss is not None:
                    loss_values.append(loss)
                    epochs.append(epoch)
    plt.plot(epochs, loss_values, label=label)

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Loss Curves for Different Configurations")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("loss_comparison.png")
print("Saved: loss_comparison.png")

# Plot LR comparison
plt.figure(figsize=(10, 6))
for folder, label in configs:
    lr_values = []
    epochs = []
    for epoch in range(num_epochs):
        log_path = os.path.join(base_log_dir, folder, f"log_epoch_{epoch}.json")
        if os.path.exists(log_path):
            with open(log_path, "r") as f:
                data = json.load(f)
                lr = data.get("lr")
                if lr is not None:
                    lr_values.append(lr)
                    epochs.append(epoch)
    plt.plot(epochs, lr_values, label=label)

plt.xlabel("Epoch")
plt.ylabel("Learning Rate")
plt.title("Learning Rate Schedules")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("lr_comparison.png")
print("Saved: lr_comparison.png")
