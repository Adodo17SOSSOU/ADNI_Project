import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from datetime import datetime
from sklearn.metrics import mean_absolute_error
from tqdm import tqdm
from itertools import product

# ===================== CONFIG ===================== #
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CSV_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split_quasiraw"
FEATURE_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/features_quasiraw"
BASE_RESULTS_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/grid_features_quasiraw_epochs"

os.makedirs(BASE_RESULTS_DIR, exist_ok=True)

# ===================== HYPERPARAMETER GRID ===================== #
lrs = [1e-3, 3e-4]
wds = [0, 1e-3, 1e-4]
bszs = [4, 8, 16, 32, 64]
epochs_list = [50, 100, 200, 400, 500]  # <<< Try different training durations

# ===================== DATA LOADING ===================== #
def load_data(csv_file, feature_dir):
    df = pd.read_csv(csv_file)
    X, y = [], []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        sid = row["Subject ID"]
        iid = str(row["Image ID"])
        age = row["Age"]
        feat_path = os.path.join(feature_dir, f"{sid}_{iid}_feat.npy")
        if os.path.exists(feat_path):
            X.append(np.load(feat_path))
            y.append(age)
        else:
            print(f"Missing: {feat_path}")
    return torch.tensor(np.stack(X), dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

print("Loading data...")
X_train, y_train = load_data(os.path.join(CSV_ROOT, "train_metadata.csv"), os.path.join(FEATURE_ROOT, "train"))
X_test_cn, y_test_cn = load_data(os.path.join(CSV_ROOT, "test_cn.csv"), os.path.join(FEATURE_ROOT, "test_cn"))
X_test_ad, y_test_ad = load_data(os.path.join(CSV_ROOT, "test_ad.csv"), os.path.join(FEATURE_ROOT, "test_ad"))

# ===================== MODEL ===================== #
class MLPRegressor(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.model(x).squeeze()

# ===================== GRID SEARCH ===================== #
for lr, wd, bs, EPOCHS in product(lrs, wds, bszs, epochs_list):
    config_name = f"lr{lr}_wd{wd}_bs{bs}_ep{EPOCHS}"
    RESULT_DIR = os.path.join(BASE_RESULTS_DIR, config_name.replace(".", "p"))
    os.makedirs(RESULT_DIR, exist_ok=True)

    print(f"\n🔹 Running: {config_name}")

    model = MLPRegressor(X_train.shape[1]).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    loss_fn = nn.L1Loss()

    train_maes, cn_maes, ad_maes = [], [], []

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(X_train.size(0))
        batch_losses = []

        for i in range(0, X_train.size(0), bs):
            idx = perm[i:i + bs]
            xb = X_train[idx].to(DEVICE)
            yb = y_train[idx].to(DEVICE)

            optimizer.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        train_mae = np.mean(batch_losses)
        train_maes.append(train_mae)

        # Eval
        model.eval()
        with torch.no_grad():
            pred_cn = model(X_test_cn.to(DEVICE)).cpu().numpy()
            mae_cn = mean_absolute_error(y_test_cn.numpy(), pred_cn)
            cn_maes.append(mae_cn)

            pred_ad = model(X_test_ad.to(DEVICE)).cpu().numpy()
            mae_ad = mean_absolute_error(y_test_ad.numpy(), pred_ad)
            ad_maes.append(mae_ad)

        scheduler.step(train_mae)

        print(f"Epoch {epoch+1}/{EPOCHS} - Train MAE: {train_mae:.2f} | CN MAE: {mae_cn:.2f} | AD MAE: {mae_ad:.2f}")

    # Save model and logs
    torch.save(model.state_dict(), os.path.join(RESULT_DIR, "model.pt"))
    pd.DataFrame({
        "epoch": np.arange(1, EPOCHS+1),
        "train_mae": train_maes,
        "test_cn_mae": cn_maes,
        "test_ad_mae": ad_maes
    }).to_csv(os.path.join(RESULT_DIR, "metrics.csv"), index=False)

    pd.DataFrame([{
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "lr": lr,
        "weight_decay": wd,
        "batch_size": bs,
        "epochs": EPOCHS,
        "final_train_mae": train_maes[-1],
        "final_test_cn_mae": cn_maes[-1],
        "final_test_ad_mae": ad_maes[-1]
    }]).to_csv(os.path.join(RESULT_DIR, "summary.csv"), index=False)

    print(f" Finished {config_name} | CN: {cn_maes[-1]:.2f} | AD: {ad_maes[-1]:.2f}")
