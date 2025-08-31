import os
import sys
sys.path.append("..")

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from monai.transforms import Compose, Resize, ToTensor
from sklearn.metrics import mean_absolute_error
from datetime import datetime
from networks.simclr_model import SimCLR3D



# ========== CONFIG ==========
DATA_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/adni-preprocessed"
CSV_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/split-csv"
CHECKPOINT = "/tsi/medical/SSL-Brain/simclr-grid/checkpoints/grid_bs4_temp0.1/pretrained_encoder.pt"
BASE_RESULTS = "grid_results_e2e"
os.makedirs(BASE_RESULTS, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 100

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

# ========== EVALUATION ==========
def evaluate(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            pred = model(x).cpu().numpy()
            preds.extend(np.atleast_1d(pred))  #ensure it's iterable
            targets.extend(y.numpy())
    return mean_absolute_error(targets, preds)

# ========== GRID ==========
GRID = [
    {"batch_size": 8, "lr": 1e-3, "weight_decay": 1e-4},
    {"batch_size": 8, "lr": 1e-4, "weight_decay": 1e-4},
    {"batch_size": 16, "lr": 1e-4, "weight_decay": 1e-5},
    {"batch_size": 16, "lr": 5e-4, "weight_decay": 1e-4},
]

# ========== RUN EACH CONFIG ==========
for config in GRID:
    name = f"bs{config['batch_size']}_lr{config['lr']}_wd{config['weight_decay']}"
    out_dir = os.path.join(BASE_RESULTS, name)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n🔹 Running: {name}")
    # Load encoder
    base_model = SimCLR3D(out_dim=128)
    base_model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    encoder = base_model.encoder
    model = AgeRegressor(encoder).to(DEVICE)

    # Data
    train_loader = DataLoader(ADNIDataset(os.path.join(CSV_DIR, "train.csv"), transform),
                              batch_size=config["batch_size"], shuffle=True, num_workers=4)
    test_cn_loader = DataLoader(ADNIDataset(os.path.join(CSV_DIR, "test_cn.csv"), transform),
                                batch_size=1, shuffle=False)
    test_ad_loader = DataLoader(ADNIDataset(os.path.join(CSV_DIR, "test_ad.csv"), transform),
                                batch_size=1, shuffle=False)

    optimizer = optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    loss_fn = nn.L1Loss()

    # Training loop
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
        avg_loss = np.mean(epoch_losses)
        losses.append(avg_loss)
        print(f" Epoch {epoch+1}/{EPOCHS} - MAE: {avg_loss:.4f}")

    # Evaluation
    mae_cn = evaluate(model, test_cn_loader)
    mae_ad = evaluate(model, test_ad_loader)
    print(f"  {name} → CN: {mae_cn:.2f}, AD: {mae_ad:.2f}")

    # Save all
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    pd.DataFrame({"epoch": list(range(1, EPOCHS+1)), "loss": losses}).to_csv(os.path.join(out_dir, "loss.csv"), index=False)
    pd.DataFrame([{
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "batch_size": config["batch_size"],
        "lr": config["lr"],
        "weight_decay": config["weight_decay"],
        "mae_test_cn": mae_cn,
        "mae_test_ad": mae_ad
    }]).to_csv(os.path.join(out_dir, "summary.csv"), index=False)
