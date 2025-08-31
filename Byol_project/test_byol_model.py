import torch
from models.byol_model import BYOL3D

# Simulate a batch of 3D MRI images (e.g., 96x96x96)
batch_size = 4
input_shape = (1, 96, 96, 96)  # (C, D, H, W)

x1 = torch.randn(batch_size, *input_shape).cuda()
x2 = torch.randn(batch_size, *input_shape).cuda()

# Instantiate BYOL model
model = BYOL3D(projection_dim=256, hidden_dim=1024).cuda()
model.eval()  # no training yet

# Forward pass
with torch.no_grad():
    p1, z1_target, p2, z2_target = model(x1, x2)
    print(f"p1 shape: {p1.shape}")
    print(f"z1_target shape: {z1_target.shape}")
    print(f"p2 shape: {p2.shape}")
    print(f"z2_target shape: {z2_target.shape}")

    # Compute BYOL loss
    loss1 = model.loss_fn(p1, z1_target)
    loss2 = model.loss_fn(p2, z2_target)
    total_loss = (loss1 + loss2) / 2
    print(f"BYOL test loss: {total_loss.item():.4f}")

# Optional: test EMA update
print("Running EMA update...")
model.update_target_network()
print(" Target network updated.")
