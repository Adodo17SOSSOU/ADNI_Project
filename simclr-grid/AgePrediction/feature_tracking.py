import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.metrics import mean_absolute_error

# ========== CONFIG ==========
CSV_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/split-csv"
FEATURE_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/features"
RESULTS_DIR = "tracked_results_feature"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 100
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4

os.makedirs(RESULTS_DIR, exist_ok=True)

# ========== LOAD DATA ==========
def load_data(csv_file, feature_dir):
    df = pd.read_csv(csv_file)
    X, y = [], []
    for _, row in df.iterrows():
        sid = row["Subject ID"]
        age = row["Age"]
        feat_file = os.path.join(feature_dir, f"{sid}_feat.npy")
        if os.path.exists(feat_file):
            X.append(np.load(feat_file))
            y.append(age)
        else:
            print(f"Missing: {feat_file}")
    return torch.tensor(np.stack(X), dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

X_train, y_train = load_data(os.path.join(CSV_DIR, "train.csv"), os.path.join(FEATURE_ROOT, "train"))
X_test_cn, y_test_cn = load_data(os.path.join(CSV_DIR, "test_cn.csv"), os.path.join(FEATURE_ROOT, "test_cn"))
X_test_ad, y_test_ad = load_data(os.path.join(CSV_DIR, "test_ad.csv"), os.path.join(FEATURE_ROOT, "test_ad"))

# ========== MODEL ==========
class MLPRegressor(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    def forward(self, x): return self.model(x).squeeze()

model = MLPRegressor(X_train.shape[1]).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
loss_fn = nn.L1Loss()

# ========== TRAINING & TRACKING ==========
loss_log = []
mae_cn_log = []
mae_ad_log = []

print(" Training with tracking...")
for epoch in range(EPOCHS):
    model.train()
    perm = torch.randperm(X_train.size(0))
    epoch_loss = []

    for i in range(0, X_train.size(0), BATCH_SIZE):
        idx = perm[i:i+BATCH_SIZE]
        xb = X_train[idx].to(DEVICE)
        yb = y_train[idx].to(DEVICE)

        optimizer.zero_grad()
        preds = model(xb)
        loss = loss_fn(preds, yb)
        loss.backward()
        optimizer.step()

        epoch_loss.append(loss.item())

    # Evaluation
    model.eval()
    with torch.no_grad():
        preds_cn = model(X_test_cn.to(DEVICE)).cpu().numpy()
        preds_ad = model(X_test_ad.to(DEVICE)).cpu().numpy()

    mae_cn = mean_absolute_error(y_test_cn.numpy(), preds_cn)
    mae_ad = mean_absolute_error(y_test_ad.numpy(), preds_ad)

    # Log
    avg_loss = np.mean(epoch_loss)
    loss_log.append(avg_loss)
    mae_cn_log.append(mae_cn)
    mae_ad_log.append(mae_ad)

    print(f"Epoch {epoch+1}/{EPOCHS} - Train MAE: {avg_loss:.4f} - Test CN MAE: {mae_cn:.2f} - Test AD MAE: {mae_ad:.2f}")

# ========== SAVE LOGS ==========
torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "mlp_model.pt"))

pd.DataFrame({"epoch": list(range(1, EPOCHS+1)), "train_mae": loss_log}).to_csv(
    os.path.join(RESULTS_DIR, "loss.csv"), index=False)

pd.DataFrame({
    "epoch": list(range(1, EPOCHS+1)),
    "mae_test_cn": mae_cn_log,
    "mae_test_ad": mae_ad_log
}).to_csv(os.path.join(RESULTS_DIR, "test_mae.csv"), index=False)

pd.DataFrame([{
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "epochs": EPOCHS,
    "lr": LR,
    "batch_size": BATCH_SIZE,
    "weight_decay": WEIGHT_DECAY,
    "final_mae_cn": mae_cn_log[-1],
    "final_mae_ad": mae_ad_log[-1]
}]).to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)

print(f"\n Done. Results saved to: {RESULTS_DIR}")

