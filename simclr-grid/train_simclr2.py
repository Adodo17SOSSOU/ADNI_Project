import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from networks.simclr_model import SimCLR3D
from simclr import SimCLR
from datasets.simclr_t1_dataset import SimCLR_T1_Dataset3D
from monai.transforms import (Compose, RandFlip, RandAffine, RandGaussianNoise,
                               Resize, RandSpatialCrop, RandCoarseDropout)
import argparse

# ---------------------
# Argparse Setup
# ---------------------
parser = argparse.ArgumentParser(description="SimCLR 3D Pretraining")
parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
parser.add_argument('--temperature', type=float, default=0.5, help='NT-Xent temperature')
parser.add_argument('--log_dir', type=str, default="logs", help='Log directory')
parser.add_argument('--checkpoint_dir', type=str, default="checkpoints", help='Checkpoint directory')
args = parser.parse_args()

# ---------------------
# Setup
# ---------------------
data_path = "/tsi/medical/SSL-Brain/FOMO25-t1-only"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------
# Data Transforms (SimCLR 3D-style)
# ---------------------
train_transform = Compose([
    RandFlip(spatial_axis=0, prob=0.5),
    RandAffine(prob=0.5, rotate_range=(0.1, 0.1, 0.1), scale_range=(0.1, 0.1, 0.1)),
    RandGaussianNoise(prob=0.5, std=0.01),
    RandSpatialCrop(roi_size=(96, 96, 96), random_center=True, random_size=False),
    RandCoarseDropout(holes=1, spatial_size=(16, 16, 16), dropout_holes=True, fill_value=0, prob=0.5),
    Resize((96, 96, 96))
])

# ---------------------
# Dataset + Loader
# ---------------------
dataset = SimCLR_T1_Dataset3D(data_path, transform=train_transform)
train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4,     pin_memory=True, drop_last=True )

# ---------------------
# Model + Optimizer + Scheduler
# ---------------------
model = SimCLR3D(out_dim=128)
optimizer = optim.Adam(model.parameters(), lr=args.lr)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

# ---------------------
# Trainer
# ---------------------
simclr_trainer = SimCLR(
    model=model,
    optimizer=optimizer,
    scheduler=scheduler,
    device=device,
    batch_size=args.batch_size,
    temperature=args.temperature,
    epochs=args.epochs,
    log_dir=args.log_dir,
    checkpoint_dir=args.checkpoint_dir
)

# ---------------------
# Run Training
# ---------------------
simclr_trainer.train(train_loader, use_amp = True)
