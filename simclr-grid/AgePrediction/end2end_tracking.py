import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from monai.transforms import Compose, Resize, ToTensor
from sklearn.metrics import mean_absolute_error

sys.path.append("..")
from networks.simclr_model import SimCLR3D

# ========== CONFIG ==========
DATA_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/adni-preprocessed"
CSV_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/split-csv"
CHECKPOINT = "/tsi/medical/SSL-Brain/simclr-grid/checkpoints/grid_bs4_temp0.1/pretrained_encoder.pt"
RESULTS_DIR = "grid_results_e2e/bs4_tracking"
os.makedirs(RESULTS_DIR, exist_ok=True)

BATCH_SIZE = 4
LR = 1e-4
WEIGHT_DECAY = 1e-5
EPOCHS = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========== TRANSFORM ==========
transform = Compose([Resize((96, 96, 96)), ToTensor()])

# ========== DATASET ==========
class ADNIDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img = np.load(row['npy_path'])
        img = self.transform(img) if self.transform else img
        return img, torch.tensor(row["Age"], dtype=torch.float32)

# ========== MODEL ==========
class AgeRegressor(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        features = self.encoder(x)
        return self.head(features).squeeze()

# ========== EVALUATION ==========
def evaluate(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            pred = model(x).cpu().numpy()
            preds.extend(np.atleast_1d(pred))
            targets.extend(y.numpy())
    return mean_absolute_error(targets, preds)

# ========== LOAD DATA ==========
train_loader = DataLoader(ADNIDataset(os.path.join(CSV_DIR, "train.csv"), transform),
                          batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
test_cn_loader = DataLoader(ADNIDataset(os.path.join(CSV_DIR, "test_cn.csv"), transform),
                            batch_size=1, shuffle=False)
test_ad_loader = DataLoader(ADNIDataset(os.path.join(CSV_DIR, "test_ad.csv"), transform),
                            batch_size=1, shuffle=False)

# ========== BUILD MODEL ==========
encoder = SimCLR3D(out_dim=128).encoder
encoder.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE), strict=False)
model = AgeRegressor(encoder).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
loss_fn = nn.L1Loss()

# ========== TRAINING ==========
train_losses, test_mae_cn, test_mae_ad = [], [], []

print(f"🔹 Starting training with bs={BATCH_SIZE}, lr={LR}, wd={WEIGHT_DECAY}")
for epoch in range(EPOCHS):
    model.train()
    epoch_loss = []

    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        preds = model(x)
        loss = loss_fn(preds.view(-1), y.view(-1))
        loss.backward()
        optimizer.step()
        epoch_loss.append(loss.item())

    train_mae = np.mean(epoch_loss)
    cn_mae = evaluate(model, test_cn_loader)
    ad_mae = evaluate(model, test_ad_loader)

    train_losses.append(train_mae)
    test_mae_cn.append(cn_mae)
    test_mae_ad.append(ad_mae)

    print(f"Epoch {epoch+1}/{EPOCHS} → Train MAE: {train_mae:.2f}, CN: {cn_mae:.2f}, AD: {ad_mae:.2f}")

# ========== SAVE RESULTS ==========
torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "model.pt"))

pd.DataFrame({
    "epoch": list(range(1, EPOCHS + 1)),
    "train_mae": train_losses,
    "test_mae_cn": test_mae_cn,
    "test_mae_ad": test_mae_ad
}).to_csv(os.path.join(RESULTS_DIR, "loss_test_curves.csv"), index=False)

pd.DataFrame([{
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "batch_size": BATCH_SIZE,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "mae_cn_final": test_mae_cn[-1],
    "mae_ad_final": test_mae_ad[-1]
}]).to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)

print(" Training done and all results saved.")
