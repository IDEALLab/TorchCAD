"""Imported-SDF primitive — load a baked sparse-brick asset as a Shape.

``imported_sdf_lookup`` reads a ``.safetensors`` asset (produced by ``torchcad
import`` / ``tc.bake_sdf``) and exposes it as a normal TorchCAD ``Shape``. It is
a lookup-table SDF (sparse grid + trilinear interpolation), not a neural net. It
has no placement parameters: compose with the existing ``translate`` /
``rotate`` / ``scale`` operations, exactly like ``neural3d`` (all three
correctly transform a wrapped shape's SDF, ``scale`` rescaling the distance).

Query design:
- Pure manual trilinear gather (NO ``F.grid_sample``) so it runs MPS-native.
- Two levels: a coarse background grid for far-field sign/magnitude, overridden
  by surface-only fine bricks where they exist.
- Box-extended far-field: outside the baked cube, ``sdf = field(clamp(p)) +
  ||p - clamp(p)||`` — continuous, restores gradient, no plateau.
- Differentiable w.r.t. query points (trilinear weights depend on p).

Heavy baking deps (gmsh/pcu/trimesh) are NOT imported here — only torch +
safetensors via ``torchcad.io.asset``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from torchcad.core import Shape
from torchcad.io.asset import AssetHeader, read_asset
from torchcad.loader import loadable_shape


def _get_device() -> torch.device:
    """Auto-select best device: cuda > mps > cpu (gather is MPS-native)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _SparseBrickField:
    """Runtime sparse-brick SDF field. Queries flat ``[K, 3]`` points -> ``[K]``.

    All tensors are fp32 on a single device. Field tensors are leaves; set
    ``learnable=True`` to make ``coarse``/``brick_data`` trainable.
    """

    def __init__(
        self,
        tensors: dict[str, Tensor],
        header: AssetHeader,
        device: torch.device,
        learnable: bool,
    ) -> None:
        self.G = header.G
        self.B = header.B
        self.S = header.S
        self.M = header.M
        self.device = device

        coarse = tensors["coarse"].to(device)  # [G+1, G+1, G+1] (z, y, x)
        brick = tensors["brick_data"].to(device)  # [M, S, S, S]
        if learnable:
            coarse = coarse.clone().requires_grad_(True)
            brick = brick.clone().requires_grad_(True)
        self.coarse = coarse
        self.brick = brick
        self.coarse_flat = coarse.reshape(-1)  # view; tracks grad if learnable
        self.brick_flat = brick.reshape(max(self.M, 1), -1)  # [M, S^3]

        self.page = tensors["page"].to(device)  # [G, G, G] (z, y, x) long
        self.lo = tensors["lo"].to(device)  # [3] (x, y, z)
        self.hi = tensors["hi"].to(device)
        self.span = (self.hi - self.lo).clamp_min(1e-12)

    def parameters(self) -> list[Tensor]:
        """Trainable field tensors (empty unless learnable)."""
        return [t for t in (self.coarse, self.brick) if t.requires_grad]

    # -- coarse trilinear gather (far-field), MPS-native ------------------
    def _coarse(self, pc: Tensor) -> Tensor:
        """Trilinear sample the (G+1)^3 coarse grid at clamped points pc [K,3]."""
        G = self.G
        u = (pc - self.lo) / self.span * G  # [K,3] in [0, G]
        i0 = torch.floor(u).long().clamp_(0, G - 1)  # corner index, 0..G-1
        f = u - i0.to(u.dtype)
        x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        sy = G + 1
        sz = (G + 1) * (G + 1)
        cf = self.coarse_flat

        def tap(cz, cy, cx):
            return cf[(z0 + cz) * sz + (y0 + cy) * sy + (x0 + cx)]

        c00 = tap(0, 0, 0) * (1 - fx) + tap(0, 0, 1) * fx
        c01 = tap(0, 1, 0) * (1 - fx) + tap(0, 1, 1) * fx
        c10 = tap(1, 0, 0) * (1 - fx) + tap(1, 0, 1) * fx
        c11 = tap(1, 1, 0) * (1 - fx) + tap(1, 1, 1) * fx
        c0 = c00 * (1 - fy) + c01 * fy
        c1 = c10 * (1 - fy) + c11 * fy
        return c0 * (1 - fz) + c1 * fz

    # -- fine brick gather (near-surface override) ------------------------
    def _bricks(self, pc: Tensor, base: Tensor) -> Tensor:
        """Override `base` with fine-brick values where pc lands in a brick."""
        G, B, S = self.G, self.B, self.S
        eff = G * B
        vc = (pc - self.lo) / self.span * eff
        vc = vc.clamp(0, eff - 1e-4)
        brick = torch.floor(vc / B).clamp(0, G - 1).long()  # [K,3] (x,y,z)
        bx, by, bz = brick[:, 0], brick[:, 1], brick[:, 2]
        bid = self.page[bz, by, bx]  # [K]
        occ = bid >= 0
        idx = occ.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return base

        m = bid[idx]
        loc = (vc[idx] - brick[idx].to(vc.dtype) * B).clamp(0, B - 1e-4)  # [k,3]
        l0 = torch.floor(loc).long().clamp(0, S - 2)
        f = loc - l0.to(loc.dtype)
        x0, y0, z0 = l0[:, 0], l0[:, 1], l0[:, 2]
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        bf = self.brick_flat

        def tap(cz, cy, cx):
            lin = ((z0 + cz) * S + (y0 + cy)) * S + (x0 + cx)
            return bf[m, lin]

        c00 = tap(0, 0, 0) * (1 - fx) + tap(0, 0, 1) * fx
        c01 = tap(0, 1, 0) * (1 - fx) + tap(0, 1, 1) * fx
        c10 = tap(1, 0, 0) * (1 - fx) + tap(1, 0, 1) * fx
        c11 = tap(1, 1, 0) * (1 - fx) + tap(1, 1, 1) * fx
        c0 = c00 * (1 - fy) + c01 * fy
        c1 = c10 * (1 - fy) + c11 * fy
        fine = c0 * (1 - fz) + c1 * fz  # [k]

        # Out-of-place scatter: autograd-safe, no manual clone of `base`.
        return base.index_copy(0, idx, fine)

    def query(self, points: Tensor) -> Tensor:
        """Signed distance at flat points [K,3] -> [K] (box-extended far-field)."""
        pc = torch.maximum(torch.minimum(points, self.hi), self.lo)  # clamp to cube
        field = self._coarse(pc)
        if self.M > 0:
            field = self._bricks(pc, field)
        outside = (points - pc).norm(dim=-1)  # 0 inside the cube, >0 outside
        return field + outside


def check_shape_def_imported_sdf_lookup(shape_def: dict[str, Any]) -> None:
    if "asset" not in shape_def:
        raise ValueError(
            "imported_sdf_lookup requires an 'asset' field pointing to a baked "
            ".safetensors file (relative to the YAML). "
            "Bake one with `torchcad import <mesh>`. Example: asset: ./part.safetensors"
        )


@loadable_shape(
    check_shape_def=check_shape_def_imported_sdf_lookup,
    skip_validation=True,  # 'asset' is a path string; bypass tensorify-driven schema
    inject=("batch_size", "yaml_dir", "device"),
    # Protect the path from $param / expression substitution so that asset
    # paths containing '/' (e.g. "assets/part.safetensors") are not mistaken
    # for division expressions by the YAML loader.
    raw_expr_args=("asset",),
)
def imported_sdf_lookup(
    asset: str | Path,
    batch_size: int,
    yaml_dir: Path,
    device: torch.device | None = None,
    learnable: bool = False,
) -> Shape:
    """Load a baked sparse-brick SDF asset as a Shape.

    Args:
        asset: Path to a ``.safetensors`` asset. Relative paths resolve against
            the YAML file's directory; ``~`` and absolute paths are honored.
        batch_size: Batch size from YAML bounds (injected).
        yaml_dir: Directory of the YAML file, for path resolution (injected).
        device: Torch device (auto cuda > mps > cpu if None) (injected).
        learnable: If True, the field tensors are trainable (default: frozen).

    Returns:
        A ``Shape`` whose SDF is the imported geometry. Has no placement
        parameters — wrap with ``translate`` / ``rotate`` / ``scale``.

    Example YAML:
        shapes:
          bracket:
            type: imported_sdf_lookup
            asset: ./bracket.safetensors
        output: bracket
    """
    if device is None:
        device = _get_device()
    device = torch.device(device)
    learnable = bool(learnable)

    # Expand "~" and accept absolute paths; only genuinely relative paths are
    # resolved against the YAML's directory (mirrors neural3d asset handling).
    asset = Path(asset).expanduser()
    asset_path = asset if asset.is_absolute() else Path(yaml_dir) / asset
    tensors, header = read_asset(asset_path, device=device, field_dtype=torch.float32)
    field = _SparseBrickField(tensors, header, device, learnable)

    def sdf_fn(p: Tensor) -> Tensor:
        """[B, N, 3] -> [B, N]. Field is shared across the batch; placement is
        applied by wrapping ops before this is called."""
        B = batch_size
        if p.shape[0] != B:
            p = p.expand(B, -1, -1)
        N = p.shape[1]
        flat = p.reshape(-1, 3)  # zero-copy view when p is [B,N,3] contiguous
        d = field.query(flat)  # [B*N]
        return d.view(B, N)

    shape = Shape(sdf_fn, batch_size=batch_size, plane=None, device=device)
    # Expose the field (and its trainable tensors) for inspection / optimization.
    shape.imported_field = field  # type: ignore[attr-defined]
    return shape
