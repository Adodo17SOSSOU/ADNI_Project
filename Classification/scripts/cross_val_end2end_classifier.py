import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from monai.transforms import Compose, Resize, ToTensor
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, 
    recall_score, f1_score, roc_auc_score
)
from sklearn.model_selection import StratifiedKFold
from datetime import datetime
import pandas as pd
from tqdm import tqdm

import sys
sys.path.append("/tsi/medical/SSL-Brain/simclr-grid/networks")
from simclr_model import SimCLR3D

# ================== CONFIG ==================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 140
BATCH_SIZE = 4
LR = 1e-4
WEIGHT_DECAY = 1e-5
N_SPLITS = 5

BASE_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Classification"
CSV_DIR = os.path.join(BASE_DIR, "metadata")
RESULTS_DIR = os.path.join(BASE_DIR, "results_classification")
CHECKPOINT = "/tsi/medical/SSL-Brain/simclr-grid/checkpoints/grid_bs4_temp0.1/pretrained_encoder.pt"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ================== TRANSFORMS ==================
transform = Compose([
    Resize((96, 96, 96)),
    ToTensor()
])

# ================== DATASET ==================
class ADNIDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        self.label_map = {"CN": 0, "AD": 1}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img = np.load(row['Absolute Path'])
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(self.label_map[row['Research Group']], dtype=torch.long)
        return img, label

dataset = ADNIDataset(os.path.join(CSV_DIR, "train.csv"), transform)
labels = dataset.data['Research Group'].map({"CN":0, "AD":1}).values

# ================== MODEL ==================
class DeepClassifier3D(nn.Module):
    def __init__(self, encoder, num_classes=2):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        features = self.encoder(x)
        return self.head(features)

def compute_metrics(model, loader):
    model.eval()
    preds, targets, probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            out = model(x)
            prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
            pred = torch.argmax(out, dim=1).cpu().numpy()
            preds.extend(pred.tolist())
            targets.extend(y.numpy().tolist())
            probs.extend(prob.tolist())
    acc = accuracy_score(targets, preds)
    bal_acc = balanced_accuracy_score(targets, preds)
    prec = precision_score(targets, preds, zero_division=0)
    rec = recall_score(targets, preds, zero_division=0)
    f1 = f1_score(targets, preds, zero_division=0)
    auc = roc_auc_score(targets, probs)
    return acc, bal_acc, prec, rec, f1, auc

# ================== K-FOLD CV ==================
kf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
results = []

print("Starting 5-Fold Cross-Validation for 3D Classifier...")
fold_idx = 1
for train_idx, val_idx in kf.split(np.arange(len(dataset)), labels):
    print(f"\n=== Fold {fold_idx}/{N_SPLITS} ===")

    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=1, shuffle=False)

    # Load pretrained encoder for each fold
    simclr = SimCLR3D(out_dim=128)
    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
    simclr.load_state_dict(checkpoint)
    encoder = simclr.encoder

    model = DeepClassifier3D(encoder).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        epoch_losses = []
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            preds = model(x)
            loss = loss_fn(preds, y)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        if (epoch+1) % 10 == 0 or epoch == 0:
            acc, bal_acc, prec, rec, f1, auc = compute_metrics(model, val_loader)
            print(f"Epoch {epoch+1}/{EPOCHS} - "
                  f"Loss: {np.mean(epoch_losses):.4f} | Acc: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

    # Evaluate after training
    acc, bal_acc, prec, rec, f1, auc = compute_metrics(model, val_loader)
    results.append([fold_idx, acc, bal_acc, prec, rec, f1, auc])
    
    # Save model for this fold
    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, f"fold_{fold_idx}_3d_classifier.pt"))
    fold_idx += 1

# ================== SAVE RESULTS ==================
df_results = pd.DataFrame(results, columns=["Fold","Accuracy","BalancedAcc","Precision","Recall","F1","ROC-AUC"])
df_results.loc['Mean'] = df_results.mean()
cv_path = os.path.join(RESULTS_DIR, "crossval_results_3d_classifier.csv")
df_results.to_csv(cv_path, index=False)
print(f"\nCross-validation complete. Results saved to {cv_path}")
print(df_results)

