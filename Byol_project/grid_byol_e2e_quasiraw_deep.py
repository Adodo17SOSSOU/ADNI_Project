import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from monai.transforms import Compose, Resize, ToTensor
from monai.networks.nets import resnet18
from sklearn.metrics import mean_absolute_error
from datetime import datetime
import pandas as pd

# ========== CONFIG ========== #
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CSV_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split_quasiraw"
CHECKPOINT = "/tsi/medical/SSL-Brain/Byol_project/checkpoints/byol_bs4_lr1e-3/byol_pretrained_encoder.pt"
BASE_RESULTS_DIR = "/tsi/medical/SSL-Brain/Byol_project/grid_age_e2e_quasiraw"
os.makedirs(BASE_RESULTS_DIR, exist_ok=True)

# ========== GRID PARAMETERS ========== #
lrs = [1e-4]
weight_decays = [1e-4]
batch_sizes = [4, 8, 16]
epochs_list = [100, 200]

GRID = [(lr, wd, bs, ep) for lr in lrs for wd in weight_decays for bs in batch_sizes for ep in epochs_list]

# ========== TRANSFORM ========== #
transform = Compose([
    Resize((96, 96, 96)),
    ToTensor()
])

# ========== DATASET ========== #
class ADNIDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img = np.load(row['Absolute Path'])  # should be 3D numpy
        if self.transform:
            img = self.transform(img)  # Now becomes (1,96,96,96)
        age = torch.tensor(row['Age'], dtype=torch.float32)
        return img, age

# ========== MODEL ========== #
class AgeRegressor(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        features = self.encoder(x)
        return self.head(features).squeeze()

# ========== EVALUATION ========== #
def evaluate(model, loader, name):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            pred = model(x).cpu().numpy().flatten()
            preds.extend(pred.tolist())
            targets.extend(y.numpy().flatten().tolist())
    mae = mean_absolute_error(targets, preds)
    print(f" {name} MAE: {mae:.2f}")
    return mae

# ========== GRID SEARCH ========== #
for lr, wd, bs, EPOCHS in GRID:
    config_name = f"lr{lr}_wd{wd}_bs{bs}_ep{EPOCHS}"
    results_dir = os.path.join(BASE_RESULTS_DIR, config_name)
    os.makedirs(results_dir, exist_ok=True)

    print(f"\n🔹 Running config: {config_name}")

    encoder = resnet18(spatial_dims=3, n_input_channels=1, num_classes=0)
    encoder.fc = nn.Identity()
    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
    encoder.load_state_dict(checkpoint)
    model = AgeRegressor(encoder).to(DEVICE)

    # Data loaders
    train_loader = DataLoader(
        ADNIDataset(os.path.join(CSV_DIR, "train_metadata.csv"), transform),
        batch_size=bs, shuffle=True, num_workers=4
    )
    test_cn_loader = DataLoader(
        ADNIDataset(os.path.join(CSV_DIR, "test_cn.csv"), transform),
        batch_size=1, shuffle=False
    )
    test_ad_loader = DataLoader(
        ADNIDataset(os.path.join(CSV_DIR, "test_ad.csv"), transform),
        batch_size=1, shuffle=False
    )

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.L1Loss()
    losses = []

    model.train()
    for epoch in range(EPOCHS):
        epoch_losses = []
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            preds = model(x)
            loss = loss_fn(preds.view(-1), y.view(-1))
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        avg = np.mean(epoch_losses)
        losses.append(avg)
        print(f"  Epoch {epoch+1}/{EPOCHS} - MAE: {avg:.4f}")

    mae_cn = evaluate(model, test_cn_loader, "Test CN")
    mae_ad = evaluate(model, test_ad_loader, "Test AD")

    torch.save(model.state_dict(), os.path.join(results_dir, "model.pt"))
    pd.DataFrame({"epoch": list(range(1, EPOCHS + 1)), "loss": losses}).to_csv(
        os.path.join(results_dir, "loss.csv"), index=False
    )

    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "epochs": EPOCHS,
        "lr": lr,
        "weight_decay": wd,
        "batch_size": bs,
        "mae_test_cn": mae_cn,
        "mae_test_ad": mae_ad
    }
    pd.DataFrame([summary]).to_csv(os.path.join(results_dir, "summary.csv"), index=False)
    print(f" Finished config: {config_name}")
