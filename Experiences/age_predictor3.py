import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from datetime import datetime
from sklearn.metrics import mean_absolute_error
from tqdm import tqdm

# ========== CONFIG ==========
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 100
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-3

CSV_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split"
FEATURE_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/features"
RESULTS_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/results_age_prediction"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ========== DATA LOADING ==========
def load_data(csv_file, feature_dir, mean=None, std=None):
    df = pd.read_csv(csv_file)
    X, y = [], []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        subject_id = row["Subject ID"]
        image_id = str(row["Image ID"])
        age = row["Age"]
        feat_file = os.path.join(feature_dir, f"{subject_id}_{image_id}_feat.npy")

        if os.path.exists(feat_file):
            feat = np.load(feat_file)
            if mean is not None and std is not None:
                feat = (feat - mean) / (std + 1e-8)
            X.append(feat)
            y.append(age)
        else:
            print(f" Missing feature file: {feat_file}")

    return torch.tensor(np.stack(X), dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# Load training data
X_train_raw, y_train = load_data(os.path.join(CSV_ROOT, "train_metadata.csv"),
                                 os.path.join(FEATURE_ROOT, "train"))

# Compute normalization stats
mean = X_train_raw.mean(dim=0).numpy()
std = X_train_raw.std(dim=0).numpy()

# Normalize training set
X_train = (X_train_raw - torch.tensor(mean)) / (torch.tensor(std) + 1e-8)

# Load and normalize test sets
X_test_cn, y_test_cn = load_data(os.path.join(CSV_ROOT, "test_cn.csv"),
                                 os.path.join(FEATURE_ROOT, "test_cn"),
                                 mean, std)

X_test_ad, y_test_ad = load_data(os.path.join(CSV_ROOT, "test_ad.csv"),
                                 os.path.join(FEATURE_ROOT, "test_ad"),
                                 mean, std)

# ========== SIMPLE MLP MODEL ==========
class SimpleMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze()

model = SimpleMLP(X_train.shape[1]).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
loss_fn = nn.L1Loss()

# ========== TRAINING ==========
loss_history = []

def train():
    model.train()
    for epoch in range(EPOCHS):
        perm = torch.randperm(X_train.size(0))
        epoch_loss = []

        for i in range(0, X_train.size(0), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            x_batch = X_train[idx].to(DEVICE)
            y_batch = y_train[idx].to(DEVICE)

            optimizer.zero_grad()
            preds = model(x_batch)
            loss = loss_fn(preds, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.item())

        mean_loss = np.mean(epoch_loss)
        loss_history.append(mean_loss)
        print(f"Epoch {epoch+1}/{EPOCHS} - MAE: {mean_loss:.4f}")

    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "simple_mlp.pt"))
    pd.DataFrame({"epoch": np.arange(1, EPOCHS+1), "loss": loss_history}) \
        .to_csv(os.path.join(RESULTS_DIR, "train_loss_simple.csv"), index=False)
    print(" Model and training loss saved.")

# ========== EVALUATION ==========
def evaluate(X, y, name):
    model.eval()
    with torch.no_grad():
        preds = model(X.to(DEVICE)).cpu().numpy()
        true = y.cpu().numpy()
        mae = mean_absolute_error(true, preds)
        print(f" {name} MAE: {mae:.2f}")
        return mae

# ========== RUN ==========
print("🔹 Training simple MLP...")
train()
mae_train = evaluate(X_train, y_train, "Train")
mae_cn = evaluate(X_test_cn, y_test_cn, "Test CN")
mae_ad = evaluate(X_test_ad, y_test_ad, "Test AD")

# ========== SUMMARY ==========
summary = {
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "epochs": EPOCHS,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "mae_train": mae_train,
    "mae_test_cn": mae_cn,
    "mae_test_ad": mae_ad
}
pd.DataFrame([summary]).to_csv(os.path.join(RESULTS_DIR, "summary_simple_mlp.csv"), index=False)
print(" Summary saved to summary_simple_mlp.csv")
