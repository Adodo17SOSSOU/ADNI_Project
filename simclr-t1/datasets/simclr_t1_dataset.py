import os
import numpy as np
import torch
from torch.utils.data import Dataset
from monai.transforms import (
    Compose, RandAffine, RandFlip, RandGaussianNoise, RandAdjustContrast,
    RandBiasField, RandGaussianSmooth, Resize, NormalizeIntensity
)

class SimCLR_T1_Dataset3D(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.file_list = [
            os.path.join(data_dir, f)
            for f in os.listdir(data_dir)
            if f.endswith("_t1.npy")
        ]
        self.transform = transform or self._default_transform()

    def _default_transform(self):
        return Compose([
            RandFlip(spatial_axis=[0, 1, 2], prob=0.5),
            RandAdjustContrast(prob=0.5),
            RandBiasField(prob=0.3),
            RandGaussianNoise(prob=0.3),
            RandAffine(prob=0.5, rotate_range=(0.1, 0.1, 0.1)),
            RandGaussianSmooth(prob=0.2),
            Resize((96, 96, 96)),
            NormalizeIntensity(nonzero=True, channel_wise=True)
        ])

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        volume = np.load(file_path)
        volume = torch.tensor(volume).float()
        aug1 = self.transform(volume.clone())
        aug2 = self.transform(volume.clone())
        return ( aug1, aug2), 0
