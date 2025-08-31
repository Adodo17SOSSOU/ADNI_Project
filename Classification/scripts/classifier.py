import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.utils import resample
from datetime import datetime
from tqdm import tqdm

# ========== CONFIG ==========
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 200
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4

CSV_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Classification/metadata"
FEATURE_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Classification/features_classification"
RESULTS_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Classification/results_classification"
os.makedirs(RESULTS_DIR, exist_ok=True)

label_map = {"CN": 0, "AD": 1}

# ========== LOAD DATA ==========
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
    return torch.tensor(np.stack(X), dtype=torch.float32), torch.tensor(y, dtype=torch.long)

# Load train & test
train_csv = pd.read_csv(os.path.join(CSV_ROOT, "train.csv"))
test_csv = pd.read_csv(os.path.join(CSV_ROOT, "test.csv"))

# Balance CN and AD in training
df_cn = train_csv[train_csv["Research Group"] == "CN"]
df_ad = train_csv[train_csv["Research Group"] == "AD"]
df_cn_bal = resample(df_cn, n_samples=len(df_ad), random_state=42)
df_train_bal = pd.concat([df_cn_bal, df_ad]).sample(frac=1).reset_index(drop=True)

# Save balanced version for reproducibility
balanced_csv_path = os.path.join(CSV_ROOT, "train_balanced.csv")
df_train_bal.to_csv(balanced_csv_path, index=False)
print(f"Balanced training CSV saved to {balanced_csv_path}")

# Load features
X_train, y_train = load_data(balanced_csv_path, os.path.join(FEATURE_ROOT, "train"))
X_test, y_test = load_data(os.path.join(CSV_ROOT, "test.csv"), os.path.join(FEATURE_ROOT, "test"))

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ========== DEEPER MLP MODEL ==========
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

model = DeepMLPClassifier(X_train.shape[1], num_classes=2).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
loss_fn = nn.CrossEntropyLoss()

# ========== TRAIN FUNCTION ==========
def train_model():
    model.train()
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
        
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {np.mean(epoch_loss):.4f}")

    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "mlp_classifier_deep.pt"))
    print("Model saved.")

# ========== EVALUATION ==========
def evaluate(X, y, name):
    model.eval()
    with torch.no_grad():
        logits = model(X.to(DEVICE))
        preds = logits.argmax(dim=1).cpu()
        acc = accuracy_score(y.cpu(), preds)
        f1 = f1_score(y.cpu(), preds)
        print(f"\n{name} Accuracy: {acc:.4f} | F1: {f1:.4f}\n")
        print("Confusion Matrix:")
        print(confusion_matrix(y.cpu(), preds))
        print("\nClassification Report:")
        print(classification_report(y.cpu(), preds, target_names=["CN", "AD"]))
        return acc, f1

# ========== RUN ==========
print("Starting training with deeper MLP and balanced training data...")
train_model()

acc, f1 = evaluate(X_test, y_test, "Test")

summary = {
    "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "epochs": EPOCHS,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "accuracy": acc,
    "f1_score": f1
}
pd.DataFrame([summary]).to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
print(f"Summary saved in: {RESULTS_DIR}/summary.csv")

