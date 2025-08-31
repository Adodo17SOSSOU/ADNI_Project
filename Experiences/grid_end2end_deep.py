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
from itertools import product
import sys

sys.path.append("/tsi/medical/SSL-Brain/simclr-grid/networks")
from simclr_model import SimCLR3D

# ========== CONFIG ==========

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 200

#CSV_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split"
#DATA_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/adni-preprocessed"
CHECKPOINT = "/tsi/medical/SSL-Brain/simclr-grid/checkpoints/grid_bs4_temp0.1/pretrained_encoder.pt"
#BASE_RESULTS_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/grid_e2e_results"


CSV_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split_quasiraw"
DATA_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/quasiraw_clean"
BASE_RESULTS_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/grid_e2e_deep_quasiraw"

os.makedirs(BASE_RESULTS_DIR, exist_ok=True)

# ========== TRANSFORM ==========

transform = Compose([
    Resize((96, 96, 96)),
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
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        features = self.encoder(x)
        return self.head(features).squeeze()

# ========== HYPERPARAMETER GRID ==========

lrs = [1e-4, 3e-4]
weight_decays = [1e-4, 1e-3]
batch_sizes = [4, 8, 16]

# ========== LOOP OVER CONFIGS ==========

for lr, wd, bsz in product(lrs, weight_decays, batch_sizes):

    config_name = f"lr{lr}_wd{wd}_bs{bsz}"
    RESULTS_DIR = os.path.join(BASE_RESULTS_DIR, config_name)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"\n🔹 Running config: {config_name}")

    # Load model
    simclr = SimCLR3D(out_dim=128)
    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
    simclr.load_state_dict(checkpoint)
    encoder = simclr.encoder
    model = AgeRegressor(encoder).to(DEVICE)

    # Load data
    train_loader = DataLoader(ADNIDataset(os.path.join(CSV_DIR, "train_metadata.csv"), transform),
                              batch_size=bsz, shuffle=True, num_workers=4)

    test_cn_loader = DataLoader(ADNIDataset(os.path.join(CSV_DIR, "test_cn.csv"), transform),
                                batch_size=1, shuffle=False)
    test_ad_loader = DataLoader(ADNIDataset(os.path.join(CSV_DIR, "test_ad.csv"), transform),
                                batch_size=1, shuffle=False)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.L1Loss()
    losses = []

    # ========== TRAIN ==========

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
        print(f"Epoch {epoch+1}/{EPOCHS} - MAE: {avg:.4f}")

    # ========== EVAL ==========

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
        print(f" {name} MAE: {mae:.2f}")
        return mae

    mae_cn = evaluate(test_cn_loader, "Test CN")
    mae_ad = evaluate(test_ad_loader, "Test AD")

    # ========== SAVE ==========

    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "model.pt"))
    pd.DataFrame({"epoch": list(range(1, EPOCHS + 1)), "loss": losses}).to_csv(
        os.path.join(RESULTS_DIR, "loss.csv"), index=False
    )

    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "lr": lr,
        "weight_decay": wd,
        "batch_size": bsz,
        "epochs": EPOCHS,
        "mae_test_cn": mae_cn,
        "mae_test_ad": mae_ad
    }
    pd.DataFrame([summary]).to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
    print(f" Saved results to {RESULTS_DIR}")
