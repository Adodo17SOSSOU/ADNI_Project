import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from monai.transforms import Compose, Resize, ToTensor
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, 
    recall_score, f1_score, roc_auc_score, confusion_matrix
)
from datetime import datetime
import pandas as pd
from tqdm import tqdm

import sys
sys.path.append("/tsi/medical/SSL-Brain/simclr-grid/networks")
from simclr_model import SimCLR3D

# ================== CONFIG ==================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 200
BATCH_SIZE = 4
LR = 1e-4
WEIGHT_DECAY = 1e-5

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

# ================== DEEP CLASSIFICATION MODEL ==================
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

# ================== LOAD PRETRAINED ENCODER ==================
print(" Loading pretrained encoder...")
simclr = SimCLR3D(out_dim=128)
checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
simclr.load_state_dict(checkpoint)
encoder = simclr.encoder

model = DeepClassifier3D(encoder).to(DEVICE)

# ================== DATALOADERS ==================
train_loader = DataLoader(
    ADNIDataset(os.path.join(CSV_DIR, "train.csv"), transform),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=4
)
test_loader = DataLoader(
    ADNIDataset(os.path.join(CSV_DIR, "test.csv"), transform),
    batch_size=1, shuffle=False
)

# ================== TRAIN ==================
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
loss_fn = nn.CrossEntropyLoss()

history = []  # to save metrics per epoch

def compute_metrics(loader):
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
    cm = confusion_matrix(targets, preds)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)
    return acc, bal_acc, prec, rec, specificity, f1, auc

print(" Starting training...")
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
    
    avg_loss = np.mean(epoch_losses)
    
    # Compute metrics on test set
    acc, bal_acc, prec, rec, spec, f1, auc = compute_metrics(test_loader)
    history.append([epoch+1, avg_loss, acc, bal_acc, prec, rec, spec, f1, auc])
    
    print(f" Epoch {epoch+1}/{EPOCHS} - "
          f"Loss: {avg_loss:.4f} | Acc: {acc:.4f} | BalAcc: {bal_acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

# ================== SAVE METRICS ==================
columns = ["epoch", "loss", "accuracy", "balanced_acc", "precision", 
           "recall_sens", "specificity", "f1_score", "roc_auc"]
df_history = pd.DataFrame(history, columns=columns)
df_history.to_csv(os.path.join(RESULTS_DIR, "metrics_e2e_classification.csv"), index=False)

# ================== FINAL EVALUATION ==================
acc, bal_acc, prec, rec, spec, f1, auc = compute_metrics(test_loader)
cm = confusion_matrix(
    [y for _, y in ADNIDataset(os.path.join(CSV_DIR, "test.csv"))],
    [torch.argmax(model(x.unsqueeze(0).to(DEVICE))).item() for x, _ in ADNIDataset(os.path.join(CSV_DIR, "test.csv"))]
)
pd.DataFrame(cm, index=["CN_True", "AD_True"], columns=["CN_Pred", "AD_Pred"]).to_csv(
    os.path.join(RESULTS_DIR, "confusion_matrix_final.csv")
)

summary = {
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "epochs": EPOCHS,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "accuracy": acc,
    "balanced_acc": bal_acc,
    "precision": prec,
    "recall_sensitivity": rec,
    "specificity": spec,
    "f1_score": f1,
    "roc_auc": auc
}
pd.DataFrame([summary]).to_csv(
    os.path.join(RESULTS_DIR, "summary_e2e_classification.csv"), index=False
)

torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "model_e2e_classification.pt"))
print(f"\n Training complete. Metrics and model saved to: {RESULTS_DIR}")

