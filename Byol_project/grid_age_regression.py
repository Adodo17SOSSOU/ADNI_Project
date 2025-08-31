import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from tqdm import tqdm
from datetime import datetime
from sklearn.metrics import mean_absolute_error

# ========== CONFIG ========== #
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 100

CSV_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split"
FEATURE_ROOT = "/tsi/medical/SSL-Brain/Byol_project/byol_features"
RESULTS_DIR = "/tsi/medical/SSL-Brain/Byol_project/grid_age_prediction"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ========== HYPERPARAMETER GRID ========== #
GRID = [
    (32, 1e-3, 1e-3),
    (32, 1e-3, 1e-4),
    (64, 3e-4, 1e-3),
    (64, 3e-4, 1e-4),
    (64, 1e-3, 1e-3),
    (64, 1e-3, 1e-4),
    (32, 3e-4, 1e-3),
    (32, 3e-4, 1e-4),
]

# ========== MODEL ========== #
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

# ========== DATA LOADING ========== #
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

    return torch.tensor(np.stack(X), dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

X_train, y_train = load_data(os.path.join(CSV_ROOT, "train_metadata.csv"), os.path.join(FEATURE_ROOT, "train"))
X_test_cn, y_test_cn = load_data(os.path.join(CSV_ROOT, "test_cn.csv"), os.path.join(FEATURE_ROOT, "test_cn"))
X_test_ad, y_test_ad = load_data(os.path.join(CSV_ROOT, "test_ad.csv"), os.path.join(FEATURE_ROOT, "test_ad"))

# ========== TRAIN + EVAL ========== #
results = []

for batch_size, lr, wd in GRID:
    print(f"\n🔹 Running: BZ={batch_size}, LR={lr}, WD={wd}")
    model = MLPRegressor(X_train.shape[1]).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.L1Loss()

    # --- Training loop ---
    model.train()
    for epoch in range(EPOCHS):
        perm = torch.randperm(X_train.size(0))
        for i in range(0, X_train.size(0), batch_size):
            idx = perm[i:i + batch_size]
            x_batch = X_train[idx].to(DEVICE)
            y_batch = y_train[idx].to(DEVICE)

            optimizer.zero_grad()
            preds = model(x_batch)
            loss = loss_fn(preds, y_batch)
            loss.backward()
            optimizer.step()

    # --- Evaluation ---
    model.eval()
    with torch.no_grad():
        pred_cn = model(X_test_cn.to(DEVICE)).cpu().numpy()
        pred_ad = model(X_test_ad.to(DEVICE)).cpu().numpy()
        mae_cn = mean_absolute_error(y_test_cn, pred_cn)
        mae_ad = mean_absolute_error(y_test_ad, pred_ad)

    print(f"🔸 MAE CN: {mae_cn:.2f} | MAE AD: {mae_ad:.2f}")

    results.append({
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": wd,
        "mae_cn": mae_cn,
        "mae_ad": mae_ad
    })

# ========== SAVE RESULTS ========== #
df = pd.DataFrame(results)
df.to_csv(os.path.join(RESULTS_DIR, "grid_results.csv"), index=False)
print(f"\n Grid search complete! Results saved to: {RESULTS_DIR}/grid_results.csv")
