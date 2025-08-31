import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from datetime import datetime
from sklearn.metrics import mean_absolute_error
from itertools import product

# ========= CONFIG =========
CSV_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/split-csv"
FEATURE_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/features"
RESULTS_BASE = "grid_results_feature"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 100
HIDDEN_DIM = 128

os.makedirs(RESULTS_BASE, exist_ok=True)

# ========= DATA LOADING =========
def load_data(csv_path, feature_dir):
    df = pd.read_csv(csv_path)
    X, y = [], []

    for _, row in df.iterrows():
        sid = row["Subject ID"]
        age = row["Age"]
        feat_path = os.path.join(feature_dir, f"{sid}_feat.npy")
        if os.path.exists(feat_path):
            X.append(np.load(feat_path))
            y.append(age)
        else:
            print(f"Missing feature for {sid}")

    return torch.tensor(np.stack(X), dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

X_train, y_train = load_data(os.path.join(CSV_DIR, "train.csv"), os.path.join(FEATURE_ROOT, "train"))
X_test_cn, y_test_cn = load_data(os.path.join(CSV_DIR, "test_cn.csv"), os.path.join(FEATURE_ROOT, "test_cn"))
X_test_ad, y_test_ad = load_data(os.path.join(CSV_DIR, "test_ad.csv"), os.path.join(FEATURE_ROOT, "test_ad"))

# ========= MODEL =========
class MLPRegressor(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(in_dim, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, 1)
        )

    def forward(self, x):
        return self.model(x).squeeze()

# ========= HYPERPARAMETER GRID =========
lrs = [1e-3, 3e-4]
wds = [1e-4, 1e-3]
bszs = [32, 64]

grid = [
    {"batch_size": b, "lr": lr, "wd": wd}
    for lr, wd, b in product(lrs, wds, bszs)
]

# ========= TRAINING & EVALUATION =========
def run_experiment(params):
    model = MLPRegressor(X_train.shape[1]).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["wd"])
    loss_fn = nn.L1Loss()
    batch_size = params["batch_size"]

    loss_log = []
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(X_train.size(0))
        epoch_loss = []

        for i in range(0, X_train.size(0), batch_size):
            idx = perm[i:i+batch_size]
            xb = X_train[idx].to(DEVICE)
            yb = y_train[idx].to(DEVICE)

            optimizer.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.item())

        mean_loss = np.mean(epoch_loss)
        loss_log.append(mean_loss)
        print(f"Run {run_name} - Epoch {epoch+1}/{EPOCHS} - MAE: {mean_loss:.4f}")

    # Evaluation
    model.eval()
    with torch.no_grad():
        pred_cn = model(X_test_cn.to(DEVICE)).cpu().numpy()
        pred_ad = model(X_test_ad.to(DEVICE)).cpu().numpy()

    mae_cn = mean_absolute_error(y_test_cn.numpy(), pred_cn)
    mae_ad = mean_absolute_error(y_test_ad.numpy(), pred_ad)

    # Save logs
    run_dir = os.path.join(RESULTS_BASE, run_name)
    os.makedirs(run_dir, exist_ok=True)

    pd.DataFrame({"epoch": list(range(1, EPOCHS + 1)), "loss": loss_log}).to_csv(os.path.join(run_dir, "train_loss.csv"), index=False)
    pd.DataFrame([{
        "run_name": run_name,
        "batch_size": batch_size,
        "lr": params["lr"],
        "weight_decay": params["wd"],
        "hidden_dim": HIDDEN_DIM,
        "epochs": EPOCHS,
        "mae_test_cn": mae_cn,
        "mae_test_ad": mae_ad,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }]).to_csv(os.path.join(run_dir, "summary.csv"), index=False)

    print(f" Run {run_name} complete. CN MAE: {mae_cn:.2f}, AD MAE: {mae_ad:.2f}")

# ========= MAIN LOOP =========
if __name__ == "__main__":
    for params in grid:
        run_name = f"lr{str(params['lr']).replace('.', '')}_wd{str(params['wd']).replace('.', '')}_bs{params['batch_size']}"
        run_experiment(params)
