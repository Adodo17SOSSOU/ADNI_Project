import torch
import torch.nn as nn
from monai.networks.nets import resnet18

class SimCLR3D(nn.Module):
    def __init__(self, out_dim=128):
        super(SimCLR3D, self).__init__()

        # 3D ResNet18 encoder from MONAI
        self.encoder = resnet18(
            spatial_dims=3,
            n_input_channels=1,  
            num_classes=out_dim  
        )

        # Projection MLP head (2-layer)
        dim_mlp = self.encoder.fc.in_features  # final feature dim
        self.encoder.fc = nn.Identity()  # remove original classifier

        self.projector = nn.Sequential(
            nn.Linear(dim_mlp, dim_mlp),
            nn.ReLU(),
            nn.Linear(dim_mlp, out_dim)
        )

    def forward(self, x):
        h = self.encoder(x)        # [B, 512]
        z = self.projector(h)      # [B, 128]
        return z
