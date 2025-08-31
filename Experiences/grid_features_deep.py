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

# ========== CONFIG ========== #
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CSV_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/split_quasiraw"
FEATURE_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/features_quasiraw"
BASE_RESULTS_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/grid_features_quasiraw_deep_epochs"

os.makedirs(BASE_RESULTS_DIR, exist_ok=True)

# ========== HYPERPARAMETER GRID ========== #
lrs = [1e-3, 3e-4]
wds = [1e-4, 1e-3]
bszs = [32, 64]
epochs_list = [300, 400, 500]  # <--- NEW: Number of epochs to search

# ========== DATA LOADING ========== #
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

X_train, y_train = load_data(os.path.join(CSV_ROOT, "train_metadata.csv"), os.path.join(FEATURE_ROOT, "train"))
X_test_cn, y_test_cn = load_data(os.path.join(CSV_ROOT, "test_cn.csv"), os.path.join(FEATURE_ROOT, "test_cn"))
X_test_ad, y_test_ad = load_data(os.path.join(CSV_ROOT, "test_ad.csv"), os.path.join(FEATURE_ROOT, "test_ad"))

# ========== DEEPER MODEL ========== #
class DeepMLPRegressor(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.model(x).squeeze()

# ========== GRID SEARCH ========== #
for lr, wd, bs, nb_epochs in product(lrs, wds, bszs, epochs_list):
    config_name = f"lr{lr}_wd{wd}_bs{bs}_ep{nb_epochs}"
    RESULT_DIR = os.path.join(BASE_RESULTS_DIR, config_name)
    os.makedirs(RESULT_DIR, exist_ok=True)

    print(f"\n🔹 Running: {config_name}")

    model = DeepMLPRegressor(X_train.shape[1]).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.L1Loss()

    train_maes, cn_maes, ad_maes = [], [], []

    for epoch in range(nb_epochs):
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

        # Eval at each epoch
        model.eval()
        with torch.no_grad():
            pred_cn = model(X_test_cn.to(DEVICE)).cpu().numpy()
            mae_cn = mean_absolute_error(y_test_cn.numpy(), pred_cn)
            cn_maes.append(mae_cn)

            pred_ad = model(X_test_ad.to(DEVICE)).cpu().numpy()
            mae_ad = mean_absolute_error(y_test_ad.numpy(), pred_ad)
            ad_maes.append(mae_ad)

        print(f"Epoch {epoch+1}/{nb_epochs} - Train MAE: {train_mae:.2f} | CN MAE: {mae_cn:.2f} | AD MAE: {mae_ad:.2f}")

    # Save model and logs
    torch.save(model.state_dict(), os.path.join(RESULT_DIR, "model.pt"))
    pd.DataFrame({
        "epoch": np.arange(1, nb_epochs+1),
        "train_mae": train_maes,
        "test_cn_mae": cn_maes,
        "test_ad_mae": ad_maes
    }).to_csv(os.path.join(RESULT_DIR, "metrics.csv"), index=False)

    pd.DataFrame([{
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "lr": lr,
        "weight_decay": wd,
        "batch_size": bs,
        "epochs": nb_epochs,
        "final_train_mae": train_maes[-1],
        "final_test_cn_mae": cn_maes[-1],
        "final_test_ad_mae": ad_maes[-1]
    }]).to_csv(os.path.join(RESULT_DIR, "summary.csv"), index=False)

    print(f" Finished {config_name} | CN: {cn_maes[-1]:.2f} | AD: {ad_maes[-1]:.2f}")
