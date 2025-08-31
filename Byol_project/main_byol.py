import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from models.byol_model import BYOL3D
from trainer.Byol_trainer import BYOLTrainer
from datasets.byol_t1_dataset import BYOL_T1_Dataset3D
from monai.transforms import (Compose, RandFlip, RandAffine, RandGaussianNoise,
                              Resize, RandSpatialCrop, RandCoarseDropout, NormalizeIntensity)
import argparse
from monai.transforms import EnsureChannelFirst

# ---------------------
# Argparse Setup
# ---------------------
parser = argparse.ArgumentParser(description="BYOL 3D Pretraining")
parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
parser.add_argument('--log_dir', type=str, default="logs/byol", help='Log directory')
parser.add_argument('--checkpoint_dir', type=str, default="checkpoints/byol", help='Checkpoint directory')
args = parser.parse_args()

# ---------------------
# Setup
# ---------------------
data_path = "/tsi/medical/SSL-Brain/FOMO25-t1-only"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------
# Data Transforms (same as SimCLR-style)
# ---------------------

train_transform = Compose([
    RandFlip(spatial_axis=[0, 1, 2], prob=0.5),
    RandAffine(
        prob=0.5,
        rotate_range=(0.1, 0.1, 0.1),
        scale_range=(0.1, 0.1, 0.1),
        padding_mode='border'
    ),
    RandGaussianNoise(prob=0.3, std=0.01),
    RandCoarseDropout(
        holes=1,
        spatial_size=(16, 16, 16),
        dropout_holes=True,
        fill_value=0,
        prob=0.5
    ),
    Resize((96, 96, 96)),
    NormalizeIntensity(nonzero=True)  
])

# ---------------------
# Dataset + Loader
# ---------------------
dataset = BYOL_T1_Dataset3D(data_path, transform=train_transform)
train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                          num_workers=4, pin_memory=True, drop_last=True)

# ---------------------
# Model + Optimizer + Scheduler
# ---------------------
model = BYOL3D(projection_dim=128)  # match SimCLR out_dim
optimizer = optim.Adam(model.parameters(), lr=args.lr)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

# ---------------------
# Trainer
# ---------------------
byol_trainer = BYOLTrainer(
    model=model,
    optimizer=optimizer,
    scheduler=scheduler,
    device=device,
    batch_size=args.batch_size,
    epochs=args.epochs,
    log_dir=args.log_dir,
    checkpoint_dir=args.checkpoint_dir
)

# ---------------------
# Run Training
# ---------------------
byol_trainer.train(train_loader, use_amp=True)
