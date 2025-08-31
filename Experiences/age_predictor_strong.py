import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from monai.transforms import Compose, Resize, ToTensor
from sklearn.metrics import mean_absolute_error
from datetime import datetime
import pandas as pd
from tqdm import tqdm

import sys
sys.path.append("/tsi/medical/SSL-Brain/simclr-grid/networks")
from simclr_model import SimCLR3D

# ========== CONFIG ==========
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 100
BATCH_SIZE = 16
LR = 1e-4
WEIGHT_DECAY = 1e-4

CSV_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split"
DATA_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/adni-preprocessed-clean"
CHECKPOINT = "/tsi/medical/SSL-Brain/simclr-grid/checkpoints/grid_bs4_temp0.1/pretrained_encoder.pt"
RESULTS_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/results_age_e2e_strong"

os.makedirs(RESULTS_DIR, exist_ok=True)

# ========== TRANSFORM ==========

transform = Compose([
    Resize((96, 96, 96)),               # Optional: ensure consistent spatial size
    ToTensor()
])

# ========== DATASET ==========

class ADNIDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img = np.load(row['Absolute Path'])

        # 🛠 Ensure correct shape: (1, 96, 96, 96)
        if img.ndim == 3:
            img = np.expand_dims(img, axis=0)  # (96, 96, 96) → (1, 96, 96, 96)
        elif img.shape[0] != 1:
            img = img[:1]  # Take only the first channel if shape is (C, D, H, W)

        img = torch.tensor(img, dtype=torch.float32)

        # Apply transforms like resizing
        if self.transform:
            img = self.transform(img)

        age = torch.tensor(row['Age'], dtype=torch.float32)
        return img, age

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

# ========== LOAD MODEL ==========
print("🔹 Loading pretrained encoder...")
simclr = SimCLR3D(out_dim=128)
checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
simclr.load_state_dict(checkpoint)
encoder = simclr.encoder

model = AgeRegressor(encoder).to(DEVICE)

# ========== DATALOADERS ==========
train_loader = DataLoader(ADNIDataset(os.path.join(CSV_DIR, "train_metadata.csv"), transform), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
test_cn_loader = DataLoader(ADNIDataset(os.path.join(CSV_DIR, "test_cn.csv"), transform), batch_size=1, shuffle=False)
test_ad_loader = DataLoader(ADNIDataset(os.path.join(CSV_DIR, "test_ad.csv"), transform), batch_size=1, shuffle=False)

# ========== TRAIN ==========
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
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
    print(f" Epoch {epoch+1}/{EPOCHS} - MAE: {avg:.4f}")

# ========== EVALUATION ==========
def evaluate(loader, name):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            pred = model(x).cpu().numpy().flatten()
            preds.extend(pred.tolist())
            targets.extend(y.numpy().flatten().tolist())
    mae = mean_absolute_error(targets, preds)
    print(f"🔸 {name} MAE: {mae:.2f}")
    return mae

mae_cn = evaluate(test_cn_loader, "Test CN")
mae_ad = evaluate(test_ad_loader, "Test AD")

# ========== SAVE ==========
torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "model_end2end.pt"))
pd.DataFrame({"epoch": list(range(1, EPOCHS + 1)), "loss": losses}).to_csv(os.path.join(RESULTS_DIR, "loss.csv"), index=False)

summary = {
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "epochs": EPOCHS,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "mae_test_cn": mae_cn,
    "mae_test_ad": mae_ad
}
pd.DataFrame([summary]).to_csv(os.path.join(RESULTS_DIR, "summary_e2e.csv"), index=False)

print(f"\n Training complete. Results saved to: {RESULTS_DIR}")

