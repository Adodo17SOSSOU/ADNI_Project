import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, 
    average_precision_score, confusion_matrix,
    balanced_accuracy_score,          # <-- added
)
from sklearn.utils import resample
from tqdm import tqdm
from datetime import datetime

# ===== CONFIG =====
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 200
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
N_SPLITS = 5  # K-Fold

CSV_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Classification/metadata"
FEATURE_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Classification/features_classification"
RESULTS_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Classification/results_classification"
os.makedirs(RESULTS_DIR, exist_ok=True)

label_map = {"CN": 0, "AD": 1}

# ===== LOAD DATA FUNCTION =====
def load_data(csv_file, feature_dir):
    df = pd.read_csv(csv_file)
    X, y = [], []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        subject_id = str(row["Subject ID"])
        image_id = str(row["Image ID"])
        label = row["Research Group"]
        feat_file = os.path.join(feature_dir, f"{subject_id}_{image_id}_feat.npy")
        if os.path.exists(feat_file) and label in label_map:
            X.append(np.load(feat_file))
            y.append(label_map[label])
    return np.stack(X), np.array(y)

# ===== Load original train/test datasets =====
X_train, y_train = load_data(os.path.join(CSV_ROOT, "train.csv"),
                             os.path.join(FEATURE_ROOT, "train"))
X_test, y_test = load_data(os.path.join(CSV_ROOT, "test.csv"),
                           os.path.join(FEATURE_ROOT, "test"))

# Combine for cross-validation
X_all = np.concatenate([X_train, X_test], axis=0)
y_all = np.concatenate([y_train, y_test], axis=0)

print(f"Combined data for CV: {X_all.shape}, Labels: {y_all.shape}")

# ===== MODEL =====
class DeepMLPClassifier(nn.Module):
    def __init__(self, in_dim, num_classes=2):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.model(x)

# ===== TRAIN FUNCTION =====
def train_model(model, X_train, y_train):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)

    for epoch in range(EPOCHS):
        perm = torch.randperm(X_train.size(0))
        epoch_loss = []

        for i in range(0, X_train.size(0), BATCH_SIZE):
            idx = perm[i:i+BATCH_SIZE]
            x_batch = X_train[idx].to(DEVICE)
            y_batch = y_train[idx].to(DEVICE)

            optimizer.zero_grad()
            logits = model(x_batch)
            loss = loss_fn(logits, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.item())

        if (epoch+1) % 20 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {np.mean(epoch_loss):.4f}")

# ===== EVALUATE FUNCTION =====
def evaluate_model(model, X_val, y_val):
    model.eval()
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        logits = model(X_val_tensor)
        preds = logits.argmax(dim=1).cpu().numpy()
        probs = torch.softmax(logits, dim=1)[:,1].cpu().numpy()

    acc = accuracy_score(y_val, preds)
    bal = balanced_accuracy_score(y_val, preds)   # <-- added
    f1 = f1_score(y_val, preds)
    roc = roc_auc_score(y_val, probs)
    pr = average_precision_score(y_val, probs)
    cm = confusion_matrix(y_val, preds)

    return acc, bal, f1, roc, pr, cm   # <-- added bal in return

# ===== K-FOLD CROSS VALIDATION =====
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

results = []
fold = 1

for train_idx, val_idx in skf.split(X_all, y_all):
    print(f"\n===== Fold {fold}/{N_SPLITS} =====")
    X_tr, X_val = X_all[train_idx], X_all[val_idx]
    y_tr, y_val = y_all[train_idx], y_all[val_idx]

    model = DeepMLPClassifier(X_all.shape[1], num_classes=2).to(DEVICE)
    train_model(model, X_tr, y_tr)

    acc, bal, f1, roc, pr, cm = evaluate_model(model, X_val, y_val)  # <-- capture bal
    results.append([fold, acc, bal, f1, roc, pr])                    # <-- store bal
    print(f"Fold {fold} Confusion Matrix:\n{cm}")

    fold += 1

# Save results
df_results = pd.DataFrame(results, columns=["Fold", "Accuracy", "BalancedAccuracy", "F1-score", "ROC-AUC", "PR-AUC"])  # <-- add column
df_results.loc['Mean'] = df_results.mean(numeric_only=True)
cv_results_path = os.path.join(RESULTS_DIR, "cv_results.csv")
df_results.to_csv(cv_results_path, index=False)

print(f"\nCross-validation complete. Results saved to {cv_results_path}")
print(df_results)
