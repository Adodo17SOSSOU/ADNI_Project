import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
)
from tqdm import tqdm
import matplotlib.pyplot as plt

# ========== CONFIG ==========
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CSV_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Classification/metadata"
FEATURE_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Classification/features_classification"
RESULTS_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Classification/results_classification"
MODEL_PATH = os.path.join(RESULTS_DIR, "mlp_classifier_deep.pt")
os.makedirs(RESULTS_DIR, exist_ok=True)

label_map = {"CN": 0, "AD": 1}

# ========== LOAD DATA ==========
def load_data(csv_file, feature_dir):
    df = pd.read_csv(csv_file)
    X, y = [], []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        subject_id = str(row["Subject ID"])
        image_id = str(row["Image ID"])
        label = row["Research Group"]
        feat_file = os.path.join(feature_dir, f"{subject_id}_{image_id}_feat.npy")
        if os.path.exists(feat_file) and label in label_map:
            X.append(np.load(feat_file))
            y.append(label_map[label])
    return torch.tensor(np.stack(X), dtype=torch.float32), torch.tensor(y, dtype=torch.long)

print("Loading test data...")
X_test, y_test = load_data(os.path.join(CSV_ROOT, "test.csv"), os.path.join(FEATURE_ROOT, "test"))
print(f"Test: {X_test.shape}")

# ========== MODEL ==========
class DeepMLPClassifier(nn.Module):
    def __init__(self, in_dim, num_classes=2):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.model(x)

# Load trained model
model = DeepMLPClassifier(X_test.shape[1]).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print(f"Loaded model from {MODEL_PATH}")

# ========== EVALUATION ==========
with torch.no_grad():
    logits = model(X_test.to(DEVICE))
    probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()  # Probability of AD
    preds = logits.argmax(dim=1).cpu().numpy()

acc = accuracy_score(y_test.cpu(), preds)
f1 = f1_score(y_test.cpu(), preds)
cm = confusion_matrix(y_test.cpu(), preds)
report = classification_report(y_test.cpu(), preds, target_names=["CN", "AD"])

print(f"\nTest Accuracy: {acc:.4f} | F1: {f1:.4f}\n")
print("Confusion Matrix:")
print(cm)
print("\nClassification Report:")
print(report)

# ========== ROC & PR CURVES ==========
fpr, tpr, _ = roc_curve(y_test.cpu().numpy(), probs)
roc_auc = auc(fpr, tpr)

precision, recall, _ = precision_recall_curve(y_test.cpu().numpy(), probs)
pr_auc = auc(recall, precision)

# Plot ROC Curve
plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.grid(True)
plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"))
plt.show()

# Plot Precision-Recall Curve
plt.figure(figsize=(6, 6))
plt.plot(recall, precision, label=f"PR Curve (AUC = {pr_auc:.2f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend(loc="lower left")
plt.grid(True)
plt.savefig(os.path.join(RESULTS_DIR, "pr_curve.png"))
plt.show()

print(f"ROC & PR curves saved to {RESULTS_DIR}")

