import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from datetime import datetime
from sklearn.metrics import mean_absolute_error

# ========== CONFIG ==========
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 100
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
RESULTS_DIR = "results_adni_run"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ========== DATA LOADING ==========
def load_data(csv_path, feature_dir):
    df = pd.read_csv(csv_path)
    X, y = [], []

    for _, row in df.iterrows():
        sid = row["Subject ID"]
        age = row["Age"]
        feat_file = os.path.join(feature_dir, f"{sid}_feat.npy")
        if os.path.exists(feat_file):
            X.append(np.load(feat_file))
            y.append(age)
        else:
            print(f" Feature file not found: {feat_file}")

    return torch.tensor(np.stack(X), dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

X_train, y_train = load_data("/tsi/medical/SSL-Brain/ADNI-Carlo/split-csv/train.csv",
                             "/tsi/medical/SSL-Brain/ADNI-Carlo/features/train")
X_test_cn, y_test_cn = load_data("/tsi/medical/SSL-Brain/ADNI-Carlo/split-csv/test_cn.csv",
                                 "/tsi/medical/SSL-Brain/ADNI-Carlo/features/test_cn")
X_test_ad, y_test_ad = load_data("/tsi/medical/SSL-Brain/ADNI-Carlo/split-csv/test_ad.csv",
                                 "/tsi/medical/SSL-Brain/ADNI-Carlo/features/test_ad")

# ========== MODEL ==========
class MLPRegressor(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.model(x).squeeze()

model = MLPRegressor(X_train.shape[1]).to(DEVICE)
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
            idx = perm[i:i+BATCH_SIZE]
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
        print(f"Epoch {epoch+1}/{EPOCHS} - MAE Loss: {mean_loss:.4f}")

    # Save model weights
    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "mlp_model.pt"))
    print(" Model saved.")

    # Save loss log
    pd.DataFrame({"epoch": np.arange(1, EPOCHS+1), "loss": loss_history}) \
        .to_csv(os.path.join(RESULTS_DIR, "train_loss.csv"), index=False)
    print(" Loss history saved.")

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
print("🔹 Starting training and evaluation...")
train()
mae_cn = evaluate(X_test_cn, y_test_cn, "Test CN")
mae_ad = evaluate(X_test_ad, y_test_ad, "Test AD")

# Save summary
summary = {
    "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "epochs": EPOCHS,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "mae_test_cn": mae_cn,
    "mae_test_ad": mae_ad
}
pd.DataFrame([summary]).to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
print(f" Summary saved to {RESULTS_DIR}/summary.csv")

