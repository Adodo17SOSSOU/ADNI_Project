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
WEIGHT_DECAY = 1e-4
CSV_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split"
FEATURE_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/features"
RESULTS_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/results_age_prediction"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ========== DATA LOADING ==========
def load_data(csv_file, feature_dir):
    df = pd.read_csv(csv_file)
    X, y = [], []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        subject_id = row["Subject ID"]
        image_id = str(row["Image ID"])
        age = row["Age"]
        feat_file = os.path.join(feature_dir, f"{subject_id}_{image_id}_feat.npy")

        if os.path.exists(feat_file):
            X.append(np.load(feat_file))
            y.append(age)
        else:
            print(f" Missing feature file: {feat_file}")

    return torch.tensor(np.stack(X), dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

X_train, y_train = load_data(os.path.join(CSV_ROOT, "train_metadata.csv"), os.path.join(FEATURE_ROOT, "train"))
X_test_cn, y_test_cn = load_data(os.path.join(CSV_ROOT, "test_cn.csv"), os.path.join(FEATURE_ROOT, "test_cn"))
X_test_ad, y_test_ad = load_data(os.path.join(CSV_ROOT, "test_ad.csv"), os.path.join(FEATURE_ROOT, "test_ad"))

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
        print(f" Epoch {epoch + 1}/{EPOCHS} - MAE Loss: {mean_loss:.4f}")

    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "mlp_model.pt"))
    print(" Model saved.")
    pd.DataFrame({"epoch": np.arange(1, EPOCHS + 1), "loss": loss_history}) \
        .to_csv(os.path.join(RESULTS_DIR, "train_loss.csv"), index=False)

# ========== EVALUATION ==========
def evaluate(X, y, name, max_samples=None):
    model.eval()

    if max_samples is not None and len(X) > max_samples:
        idx = np.random.choice(len(X), size=max_samples, replace=False)
        X = X[idx]
        y = y[idx]

    with torch.no_grad():
        preds = model(X.to(DEVICE)).cpu().numpy()
        true = y.cpu().numpy()
        mae = mean_absolute_error(true, preds)
        print(f" {name} MAE (on {len(y)} samples): {mae:.2f}")
        return mae

# ========== RUN ==========
print(" Starting training and evaluation...")
train()

#  Balance test sample sizes
n_eval = min(len(X_test_cn), len(X_test_ad))

mae_cn = evaluate(X_test_cn, y_test_cn, "Test CN", max_samples=n_eval)
mae_ad = evaluate(X_test_ad, y_test_ad, "Test AD", max_samples=n_eval)

# ========== SAVE SUMMARY ==========
summary = {
    "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "epochs": EPOCHS,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "mae_test_cn": mae_cn,
    "mae_test_ad": mae_ad,
    "samples_tested": n_eval
}
pd.DataFrame([summary]).to_csv(os.path.join(RESULTS_DIR, "summary_balanced_test.csv"), index=False)
print(f" Summary saved in: {RESULTS_DIR}/summary_balanced_test.csv")

