# train_simclr.py
import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from networks.simclr_model import SimCLR3D
from simclr import SimCLR
from datasets.simclr_t1_dataset import SimCLR_T1_Dataset3D
from monai.transforms import Compose, RandFlip, RandAffine, RandGaussianNoise, Resize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--distributed', action='store_true')
    args = parser.parse_args()

    # ========================
    # Distributed Setup
    # ========================
    if args.distributed:
        dist.init_process_group(backend='nccl')
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ========================
    # Transforms
    # ========================
    train_transform = Compose([
        RandFlip(spatial_axis=0, prob=0.5),
        RandAffine(prob=0.5, rotate_range=(0.1, 0.1, 0.1), scale_range=(0.1, 0.1, 0.1)),
        RandGaussianNoise(prob=0.5, std=0.01),
        Resize((96, 96, 96))
    ])

    # ========================
    # Dataset and DataLoader
    # ========================
    data_path = "/tsi/medical/SSL-Brain/FOMO25-t1-only"
    dataset = SimCLR_T1_Dataset3D(data_path, transform=train_transform)
    if args.distributed:
        sampler = DistributedSampler(dataset)
        shuffle = False
    else:
        sampler = None
        shuffle = True

    train_loader = DataLoader(
        dataset,
        batch_size=8,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True
    )

    # ========================
    # Model and Training Setup
    # ========================
    model = SimCLR3D(out_dim=128)
    if args.distributed:
        model = nn.parallel.DistributedDataParallel(model.to(device), device_ids=[local_rank])
    else:
        model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

    simclr_trainer = SimCLR(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        batch_size=8,
        temperature=0.5,
        epochs=100,
        log_dir="logs",
        checkpoint_dir="checkpoints"
    )

    simclr_trainer.train(train_loader, use_amp=True)


if __name__ == '__main__':
    main()
