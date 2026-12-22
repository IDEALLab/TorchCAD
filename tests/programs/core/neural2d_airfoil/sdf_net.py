"""Conditional SDF network with Fourier positional encoding.

Maps (Ma, Re, Cl, x, y) -> (signed distance, angle of attack).
Fourier encoding on spatial coords, raw normalized conditions concatenated.
AoA predicted from conditions only via separate head.
"""

import math

import torch
from torch import Tensor, nn


class FourierEncoder(nn.Module):
    """NeRF-style Fourier positional encoding for 2D spatial coordinates.

    Args:
        n_bands: number of frequency bands (L)
        input_dim: dimension of input coordinates (default 2 for x,y)
    """

    freqs: Tensor

    def __init__(self, n_bands: int = 10, input_dim: int = 2):
        super().__init__()
        self.n_bands = n_bands
        self.input_dim = input_dim
        # output: input_dim * (2 * n_bands) + input_dim (identity)
        self.output_dim = input_dim * (2 * n_bands + 1)
        freqs = 2.0 ** torch.arange(n_bands).float()  # [1, 2, 4, ..., 2^(L-1)]
        self.register_buffer("freqs", freqs)

    def forward(self, x: Tensor) -> Tensor:
        """Encode spatial coordinates.

        Args:
            x: [..., input_dim] coordinates

        Returns:
            [..., output_dim] Fourier features
        """
        # x: [..., D], freqs: [L]
        # outer product: [..., D, L]
        scaled = x.unsqueeze(-1) * self.freqs * math.pi
        # [..., D*L] each for sin and cos
        sin_feat = scaled.sin().flatten(-2)
        cos_feat = scaled.cos().flatten(-2)
        return torch.cat([x, sin_feat, cos_feat], dim=-1)


class AirfoilSDFNet(nn.Module):
    """Conditional SDF network for airfoil shapes.

    Two outputs:
    - SDF: Fourier(x,y) + norm(Ma,Re,Cl) -> MLP with skip -> signed distance
    - AoA: norm(Ma,Re,Cl) -> small MLP -> angle of attack (no spatial dependence)

    Args:
        fourier_bands: number of Fourier frequency bands
        hidden_dim: width of hidden layers
        cond_dim: dimension of condition vector (Ma, Re, Cl)
        aoa_hidden_layers: number of hidden layers in AoA head
        aoa_hidden_dim: width of AoA hidden layers
    """

    def __init__(
        self,
        fourier_bands: int = 10,
        hidden_dim: int = 512,
        cond_dim: int = 3,
        aoa_hidden_layers: int = 4,
        aoa_hidden_dim: int = 128,
    ):
        super().__init__()
        self.encoder = FourierEncoder(n_bands=fourier_bands, input_dim=2)
        spatial_dim = self.encoder.output_dim  # 2*(2*L+1) = 42 for L=10
        input_dim = spatial_dim + cond_dim

        # SDF trunk: first block (3 layers)
        self.block1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        # SDF trunk: second block with skip connection (3 layers + output)
        self.block2_in = nn.Linear(hidden_dim + input_dim, hidden_dim)
        self.block2 = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden_dim, 1)

        # AoA head: conditions only -> scalar
        aoa_layers: list[nn.Module] = [nn.Linear(cond_dim, aoa_hidden_dim), nn.GELU()]
        for _ in range(aoa_hidden_layers - 1):
            aoa_layers += [nn.Linear(aoa_hidden_dim, aoa_hidden_dim), nn.GELU()]
        aoa_layers.append(nn.Linear(aoa_hidden_dim, 1))
        self.aoa_head = nn.Sequential(*aoa_layers)

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier uniform initialization on all linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, xy: Tensor, cond: Tensor) -> tuple[Tensor, Tensor]:
        """Forward pass.

        Args:
            xy: [B, Q, 2] spatial coordinates
            cond: [B, 3] condition vector (Ma, Re, Cl), already normalized

        Returns:
            (sdf, aoa): ([B, Q] SDF values, [B] angle of attack)
        """
        B, Q, _ = xy.shape

        # encode spatial coords
        feat_xy = self.encoder(xy)  # [B, Q, spatial_dim]

        # expand conditions to match query points
        cond_exp = cond.unsqueeze(1).expand(B, Q, -1)  # [B, Q, 3]

        # concatenate
        x = torch.cat([feat_xy, cond_exp], dim=-1)  # [B, Q, input_dim]
        inp = x

        # first block
        x = self.block1(x)  # [B, Q, hidden_dim]

        # skip connection
        x = torch.cat([x, inp], dim=-1)  # [B, Q, hidden_dim + input_dim]
        x = self.block2_in(x)
        x = self.block2(x)

        # SDF output
        sdf = self.head(x).squeeze(-1)  # [B, Q]

        # AoA output (conditions only)
        aoa = self.aoa_head(cond).squeeze(-1)  # [B]

        return sdf, aoa
