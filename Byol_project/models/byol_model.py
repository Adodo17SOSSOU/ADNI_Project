import torch
import torch.nn as nn
from monai.networks.nets import resnet18
import copy

class BYOL3D(nn.Module):
    def __init__(self, projection_dim=256, hidden_dim=1024):
        super().__init__()

        # --- ONLINE NETWORK ---
        self.encoder = resnet18(spatial_dims=3, n_input_channels=1, num_classes=0)
        dim_mlp = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()

        self.projector = nn.Sequential(
            nn.Linear(dim_mlp, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim)
        )

        self.predictor = nn.Sequential(
            nn.Linear(projection_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim)
        )

        # --- TARGET NETWORK ---
        self.target_encoder = copy.deepcopy(self.encoder)
        self.target_projector = copy.deepcopy(self.projector)

        # Freeze target network
        for param in self.target_encoder.parameters():
            param.requires_grad = False
        for param in self.target_projector.parameters():
            param.requires_grad = False

    def forward(self, x1, x2):
        # Online network
        z1 = self.projector(self.encoder(x1))
        p1 = self.predictor(z1)

        z2 = self.projector(self.encoder(x2))
        p2 = self.predictor(z2)

        # Target network (no gradients)
        with torch.no_grad():
            z1_target = self.target_projector(self.target_encoder(x2))
            z2_target = self.target_projector(self.target_encoder(x1))

        return p1, z1_target, p2, z2_target

    def loss_fn(self, p, z):
        p = nn.functional.normalize(p, dim=1)
        z = nn.functional.normalize(z, dim=1)
        return 2 - 2 * (p * z).sum(dim=1).mean()

    def update_target_network(self, ema_decay=0.996):
        for online, target in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            target.data = ema_decay * target.data + (1 - ema_decay) * online.data
        for online, target in zip(self.projector.parameters(), self.target_projector.parameters()):
            target.data = ema_decay * target.data + (1 - ema_decay) * online.data

