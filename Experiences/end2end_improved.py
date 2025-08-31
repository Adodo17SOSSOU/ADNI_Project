import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from datetime import datetime
from sklearn.metrics import mean_absolute_error
from tqdm import tqdm

# ========== CONFIG ========== #
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 150
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4

CSV_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split"
FEATURE_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/features"
RESULTS_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/results_simple_mlp"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ========== DATA LOADING ========== #
def load_data(csv_file, feature_dir):
    df = pd.read_csv(csv_file)
    X, y = [], []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        subject_id = row["Subject ID"]
        image_id = str(row["Image ID"])
        age = row["Age"]
        feat_path = os.path.join(feature_dir, f"{subject_id}_{image_id}_feat.npy")

        if os.path.exists(feat_path):
            X.append(np.load(feat_path))
            y.append(age)
        else:
            print(f" Missing feature: {feat_path}")

    return torch.tensor(np.stack(X), dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

X_train, y_train = load_data(os.path.join(CSV_ROOT, "train_metadata.csv"),
                             os.path.join(FEATURE_ROOT, "train"))
X_test_cn, y_test_cn = load_data(os.path.join(CSV_ROOT, "test_cn.csv"),
                                 os.path.join(FEATURE_ROOT, "test_cn"))
X_test_ad, y_test_ad = load_data(os.path.join(CSV_ROOT, "test_ad.csv"),
                                 os.path.join(FEATURE_ROOT, "test_ad"))

# ========== SIMPLE MLP ========== #

class SimpleMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=0.1),      # Light regularization
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze()

model = SimpleMLP(X_train.shape[1]).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
loss_fn = nn.L1Loss()

# ========== TRAINING ========== #
losses = []

def train():
    model.train()
    for epoch in range(EPOCHS):
        perm = torch.randperm(X_train.size(0))
        epoch_losses = []

        for i in range(0, X_train.size(0), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            x_batch = X_train[idx].to(DEVICE)
            y_batch = y_train[idx].to(DEVICE)

            optimizer.zero_grad()
            preds = model(x_batch)
            loss = loss_fn(preds, y_batch)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        mean_loss = np.mean(epoch_losses)
        losses.append(mean_loss)
        print(f"Epoch {epoch+1}/{EPOCHS} - Train MAE: {mean_loss:.4f}")

    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "model.pt"))
    pd.DataFrame({"epoch": list(range(1, EPOCHS + 1)), "loss": losses}) \
        .to_csv(os.path.join(RESULTS_DIR, "train_loss.csv"), index=False)
    print(" Model and training loss saved.")

# ========== EVALUATION ========== #
def evaluate(X, y, label):
    model.eval()
    with torch.no_grad():
        preds = model(X.to(DEVICE)).cpu().numpy()
        true = y.cpu().numpy()
        mae = mean_absolute_error(true, preds)
        print(f"🔸 {label} MAE: {mae:.2f}")
        return mae, preds[:5], true[:5]

# ========== RUN ========== #
print("🔹 Starting training...")
train()

mae_train, _, _ = evaluate(X_train, y_train, "Train")
mae_cn, preds_cn, true_cn = evaluate(X_test_cn, y_test_cn, "Test CN")
mae_ad, preds_ad, true_ad = evaluate(X_test_ad, y_test_ad, "Test AD")

print("\n🔍 Predictions vs True (first 5):")
print("CN  → Preds:", preds_cn.round(2), "\n     True:", true_cn)
print("AD  → Preds:", preds_ad.round(2), "\n     True:", true_ad)

# ========== SAVE SUMMARY ========== #
summary = {
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "epochs": EPOCHS,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "batch_size": BATCH_SIZE,
    "mae_train": mae_train,
    "mae_test_cn": mae_cn,
    "mae_test_ad": mae_ad
}
pd.DataFrame([summary]).to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
print(" Summary saved.")
