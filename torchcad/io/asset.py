"""Read/write TorchCAD sparse-brick SDF assets (``.safetensors``).

An asset is a two-level sparse signed-distance field baked from an imported
mesh / B-rep:

- ``coarse``      ``[G+1, G+1, G+1]`` fp16 background grid (z, y, x) for far-field.
- ``brick_data``  ``[M, S, S, S]`` fp16 fine samples, one ``S=B+1`` brick per
                  surface-occupied cell (z, y, x within a brick).
- ``page``        ``[G, G, G]`` int32, maps a coarse cell (z, y, x) to a brick id
                  in ``brick_data`` or ``-1`` if no brick.
- ``lo`` / ``hi`` ``[3]`` fp32 world-space cube bounds (x, y, z).

Effective resolution is ``G * B`` at O(surface area) memory. The scalar/string
metadata travels in the safetensors metadata block as one JSON object so the
file is fully self-describing (no sidecar).

This module is intentionally light: ``torch`` + ``safetensors`` only, so the
runtime reader never pulls the heavy ``[import]`` baking deps.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

# Bump only on a backward-incompatible change to the tensor layout below.
SCHEMA_VERSION = 1

# The exact set of tensors every asset blob carries.
_TENSOR_KEYS = ("coarse", "brick_data", "page", "lo", "hi")

_METADATA_KEY = "torchcad_asset"


class MeshImportError(Exception):
    """Raised when geometry cannot be turned into a valid SDF asset.

    Subtypes carry an actionable message (e.g. non-watertight / no enclosed
    volume / multi-body / unreadable format / tessellation failure). Surfaced
    as a non-zero CLI exit, a Python exception, or a GUI dialog.
    """


@dataclass
class AssetHeader:
    """Self-describing metadata for a baked SDF asset.

    Tensor shapes are derived from this header on load and cross-checked
    against the actual tensors. ``lo`` / ``hi`` live in the tensor block (fp32)
    for exactness, not here.
    """

    # Geometry / grid layout.
    G: int  # coarse cells per axis
    B: int  # fine cells per brick (S = B + 1 samples)
    S: int  # samples per brick axis (== B + 1)
    M: int  # number of occupied bricks
    eff_res: int  # effective resolution == G * B

    # Provenance / interpretation.
    sign_convention: str = "negative_inside"
    units: str | None = None  # e.g. "mm" when known (STEP), else None
    source_sha256: str | None = None
    source_name: str | None = None
    quality: str | None = None  # "normal" | "fine" | "custom"
    bake_params: dict[str, Any] = field(default_factory=dict)
    torchcad_version: str | None = None
    schema_version: int = SCHEMA_VERSION

    def to_metadata(self) -> dict[str, str]:
        """Encode as the single-string safetensors metadata block."""
        return {_METADATA_KEY: json.dumps(asdict(self), sort_keys=True)}

    @classmethod
    def from_metadata(cls, metadata: dict[str, str] | None) -> "AssetHeader":
        if not metadata or _METADATA_KEY not in metadata:
            raise MeshImportError(
                "Asset file is missing its TorchCAD header. It was not produced "
                "by `torchcad import` / `tc.bake_sdf` — re-bake the source mesh."
            )
        raw = json.loads(metadata[_METADATA_KEY])
        # Tolerate unknown future keys by filtering to known fields.
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in known})


def write_asset(
    path: str | Path,
    *,
    coarse: torch.Tensor,
    brick_data: torch.Tensor,
    page: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    header: AssetHeader,
) -> Path:
    """Write a sparse-brick SDF asset to ``path`` (``.safetensors``).

    Field tensors are stored fp16 (``coarse``, ``brick_data``), the page table
    int32, bounds fp32. Shapes are validated against ``header`` before writing.

    Returns:
        The resolved output path.
    """
    path = Path(path)

    G, B, S, M = header.G, header.B, header.S, header.M
    if S != B + 1:
        raise ValueError(f"header.S ({S}) must equal B + 1 ({B + 1})")
    if header.eff_res != G * B:
        raise ValueError(f"header.eff_res ({header.eff_res}) must equal G*B ({G * B})")

    expected = {
        "coarse": (G + 1, G + 1, G + 1),
        "brick_data": (M, S, S, S),
        "page": (G, G, G),
        "lo": (3,),
        "hi": (3,),
    }
    actual = {
        "coarse": tuple(coarse.shape),
        "brick_data": tuple(brick_data.shape),
        "page": tuple(page.shape),
        "lo": tuple(lo.shape),
        "hi": tuple(hi.shape),
    }
    for key, want in expected.items():
        if actual[key] != want:
            raise ValueError(
                f"asset tensor '{key}' has shape {actual[key]}, header implies {want}"
            )

    tensors = {
        # Contiguous + cast to the on-disk dtypes. safetensors requires CPU.
        "coarse": coarse.detach().to("cpu", torch.float16).contiguous(),
        "brick_data": brick_data.detach().to("cpu", torch.float16).contiguous(),
        "page": page.detach().to("cpu", torch.int32).contiguous(),
        "lo": lo.detach().to("cpu", torch.float32).contiguous(),
        "hi": hi.detach().to("cpu", torch.float32).contiguous(),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path), metadata=header.to_metadata())
    return path


def read_asset(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    field_dtype: torch.dtype = torch.float32,
) -> tuple[dict[str, torch.Tensor], AssetHeader]:
    """Read an SDF asset blob.

    Field tensors (``coarse``, ``brick_data``) are upcast to ``field_dtype``
    (fp32 by default) ONCE here, so the query hot path never casts per call.
    ``page`` stays int (as long) and ``lo``/``hi`` stay fp32.

    Args:
        path: Path to a ``.safetensors`` asset.
        device: Device to place tensors on.
        field_dtype: Working dtype for the fp16 field tensors.

    Returns:
        ``(tensors, header)`` where ``tensors`` has keys
        ``coarse, brick_data, page, lo, hi``.

    Raises:
        MeshImportError: If the file is missing tensors or its header.
    """
    path = Path(path)
    if not path.exists():
        raise MeshImportError(
            f"SDF asset not found: {path}. Bake it with `torchcad import` first."
        )

    # safetensors exposes metadata only via a separate read; load_file drops it.
    with open(path, "rb") as fh:
        import struct

        n = struct.unpack("<Q", fh.read(8))[0]
        meta_header = json.loads(fh.read(n))
    metadata = meta_header.get("__metadata__")
    header = AssetHeader.from_metadata(metadata)

    raw = load_file(str(path), device=str(device))
    missing = [k for k in _TENSOR_KEYS if k not in raw]
    if missing:
        raise MeshImportError(
            f"SDF asset {path} is missing tensors {missing}; it may be corrupt "
            f"or from an incompatible version (schema {header.schema_version})."
        )

    tensors = {
        "coarse": raw["coarse"].to(field_dtype),
        "brick_data": raw["brick_data"].to(field_dtype),
        "page": raw["page"].to(torch.long),
        "lo": raw["lo"].to(torch.float32),
        "hi": raw["hi"].to(torch.float32),
    }
    return tensors, header
