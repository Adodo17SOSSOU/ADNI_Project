import os
import json
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend (important for headless environments)
import matplotlib.pyplot as plt

log_dir = "logs/grid_bs4_temp0.1"
output_path = "loss_curve.png"

loss_values = []
epochs = []

for epoch in range(100):
    log_path = os.path.join(log_dir, f"log_epoch_{epoch}.json")
    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            data = json.load(f)
            loss = data.get("loss")
            if loss is not None:
                epochs.append(epoch)
                loss_values.append(loss)

plt.figure()
plt.plot(epochs, loss_values, marker='o')
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Loss Curve over Epochs")
plt.grid(True)
plt.tight_layout()

plt.savefig(output_path)
print(f"Plot saved as {output_path}")
