import numpy as np
import torch
from torch import nn


class SirenLayer(nn.Module):
    def __init__(self, in_features, out_features, is_first=False, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            if self.is_first:
                # First layer: uniform in [-1/in, 1/in]
                bound = 1.0 / self.linear.in_features
            else:
                # Hidden layers: uniform in [-sqrt(6/in)/omega_0, sqrt(6/in)/omega_0]
                bound = np.sqrt(6.0 / self.linear.in_features) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-bound, bound)

    def forward(self, x):
        if self.is_first:
            return torch.sin(self.omega_0 * self.linear(x))
        return torch.sin(self.linear(x))


class SphereSiren(nn.Module):
    def __init__(self, latent_dim=1, hidden_dim=128, num_layers=4, omega_0=30.0):
        super().__init__()

        # Input: xyz (3) + latent (latent_dim)
        in_dim = 3 + latent_dim

        layers = []
        layers.append(SirenLayer(in_dim, hidden_dim, is_first=True, omega_0=omega_0))

        for _ in range(num_layers - 2):
            layers.append(SirenLayer(hidden_dim, hidden_dim, omega_0=omega_0))

        # Final layer: linear (no sine), standard init
        self.final = nn.Linear(hidden_dim, 1)
        with torch.no_grad():
            bound = np.sqrt(6.0 / hidden_dim) / omega_0
            self.final.weight.uniform_(-bound, bound)
            self.final.bias.zero_()

        self.layers = nn.ModuleList(layers)

    def forward(self, coords, latent):
        """
        coords: (B, 3) xyz positions
        latent: (B, latent_dim) latent codes
        """
        x = torch.cat([coords, latent], dim=-1)

        for layer in self.layers:
            x = layer(x)

        return self.final(x)

    def forward_with_grad(self, coords, latent):
        """Forward pass that also returns gradient w.r.t. coords for Eikonal loss."""
        coords = coords.requires_grad_(True)
        sdf = self.forward(coords, latent)

        grad = torch.autograd.grad(
            outputs=sdf,
            inputs=coords,
            grad_outputs=torch.ones_like(sdf),
            create_graph=True,
            retain_graph=True,
        )[0]

        return sdf, grad
