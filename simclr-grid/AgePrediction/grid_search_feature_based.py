import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from datetime import datetime
from sklearn.metrics import mean_absolute_error

# ========= CONFIG =========
CSV_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/split-csv"
FEATURE_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/features"
RESULTS_BASE = "grid_results_feature"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 100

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
    def __init__(self, in_dim, hidden):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x):
        return self.model(x).squeeze()

# ========= HYPERPARAMETER GRID =========
grid = [
    {"batch_size": 16, "lr": 1e-3, "hidden": 64},
    {"batch_size": 16, "lr": 1e-4, "hidden": 64},
    {"batch_size": 32, "lr": 1e-3, "hidden": 128},
    {"batch_size": 32, "lr": 1e-4, "hidden": 128},
]

# ========= TRAINING & EVALUATION =========
def run_experiment(params, run_id):
    model = MLPRegressor(X_train.shape[1], params["hidden"]).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=params["lr"])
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
        print(f"Run {run_id} - Epoch {epoch+1}/{EPOCHS} - MAE: {mean_loss:.4f}")

    # Evaluation
    model.eval()
    with torch.no_grad():
        pred_cn = model(X_test_cn.to(DEVICE)).cpu().numpy()
        pred_ad = model(X_test_ad.to(DEVICE)).cpu().numpy()

    mae_cn = mean_absolute_error(y_test_cn.numpy(), pred_cn)
    mae_ad = mean_absolute_error(y_test_ad.numpy(), pred_ad)

    # Save
    run_dir = os.path.join(RESULTS_BASE, f"run_{run_id}")
    os.makedirs(run_dir, exist_ok=True)

    torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))
    pd.DataFrame({"epoch": list(range(1, EPOCHS + 1)), "loss": loss_log}).to_csv(os.path.join(run_dir, "train_loss.csv"), index=False)
    pd.DataFrame([{
        "run_id": run_id,
        "batch_size": batch_size,
        "lr": params["lr"],
        "hidden_dim": params["hidden"],
        "epochs": EPOCHS,
        "mae_test_cn": mae_cn,
        "mae_test_ad": mae_ad,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }]).to_csv(os.path.join(run_dir, "summary.csv"), index=False)

    print(f" Run {run_id} complete. CN MAE: {mae_cn:.2f}, AD MAE: {mae_ad:.2f}")


# ========= MAIN LOOP =========
if __name__ == "__main__":
    for i, params in enumerate(grid):
        run_experiment(params, run_id=i)
