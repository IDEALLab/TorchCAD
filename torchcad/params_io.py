"""Save/load a ``[B, N]`` design-parameter tensor + a YAML compatibility fingerprint.

A "param batch" is a ``[B, N]`` tensor whose row ``k`` is one design's parameter
vector; column ``j`` maps positionally to the ``j``-th name in a TorchCAD YAML's
``params:`` block. This module persists such a tensor alongside the metadata
needed to safely reload it against a YAML later (the GUI Params mode, or any batch
substitution done in code):

  - :func:`yaml_fingerprint` hashes the *parsed* YAML. Parsing drops comments,
    whitespace and quoting, so two YAMLs that differ only in comments share a
    fingerprint, but any functional change (a renamed or reordered param, a
    changed shape) does not. Key order is preserved, so the column->name mapping
    the tensor relies on is part of the fingerprint.
  - :func:`save_param_batch` stamps the artifact with that fingerprint plus the
    ordered param names; :func:`load_param_batch` returns the tensor and that
    metadata so the caller can refuse a tensor saved against a functionally
    different YAML.

Formats: ``.safetensors`` (metadata in the native header, recommended) or
``.pt`` / ``.pth`` (a dict ``{"params": tensor, "meta": {...}}``). A bare tensor
``.pt`` with no metadata also loads, with ``meta=None`` (unverified).
"""

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from torch import Tensor

_FORMAT = "torchcad-param-batch-v1"
_TENSOR_KEY = "params"


def yaml_fingerprint(path: "str | Path") -> str:
    """Return a SHA-256 of the parsed YAML, insensitive to comments/formatting only.

    Parsing drops comments, whitespace and quoting; serializing with key order
    preserved keeps the fingerprint sensitive to param order (the column->name
    mapping depends on it) and to any functional change in the program. Use the
    same function on save and load so the two fingerprints are comparable.
    """
    config = (
        yaml.load(
            Path(path).read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        )
        or {}
    )
    blob = json.dumps(config, sort_keys=False, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def save_param_batch(
    path: "str | Path",
    tensor: "Tensor",
    *,
    yaml_path: "str | Path",
    param_names: "list[str]",
) -> None:
    """Write a ``[B, N]`` design tensor stamped for ``yaml_path``.

    Args:
        path: Output file; ``.safetensors`` (recommended) or ``.pt`` / ``.pth``.
        tensor: ``[B, N]`` tensor; row = one design, column ``j`` ->
            ``param_names[j]``.
        yaml_path: The YAML the columns map against. Its fingerprint is stored so
            a later reload can verify the YAML has not functionally changed.
        param_names: Ordered names the columns map to (the YAML ``params:`` order).

    Raises:
        ValueError: If ``tensor`` is not 2-D or its column count differs from
            ``len(param_names)``.
    """
    import torch

    if tensor.dim() != 2:
        raise ValueError(
            f"param batch must be 2-D [B, N], got shape {tuple(tensor.shape)}"
        )
    names = list(param_names)
    if tensor.shape[1] != len(names):
        raise ValueError(
            f"tensor has {tensor.shape[1]} columns but {len(names)} param names "
            f"were given; they must match"
        )
    meta = {
        "format": _FORMAT,
        "yaml_fingerprint": yaml_fingerprint(yaml_path),
        "yaml_name": Path(yaml_path).stem,
        "param_names": json.dumps(names),
    }
    tensor = tensor.detach().cpu().contiguous().float()
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import save_file

        save_file({_TENSOR_KEY: tensor}, str(path), metadata=meta)
    else:
        torch.save({_TENSOR_KEY: tensor, "meta": meta}, str(path))


def load_param_batch(path: "str | Path") -> "tuple[Tensor, dict[str, Any] | None]":
    """Load a ``[B, N]`` design tensor and its metadata (or ``None`` if unstamped).

    Returns:
        ``(tensor, meta)`` where ``meta`` is the dict written by
        :func:`save_param_batch` (keys ``format``, ``yaml_fingerprint``,
        ``yaml_name``, ``param_names``) or ``None`` for a bare tensor with no
        metadata. ``param_names`` is decoded back to a list when present.

    Raises:
        ValueError: If the file is neither a 2-D tensor nor a dict carrying a
            ``params`` tensor.
    """
    import torch

    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as handle:
            tensor = handle.get_tensor(_TENSOR_KEY)
            meta = dict(handle.metadata() or {}) or None
    else:
        obj = torch.load(str(path), map_location="cpu")
        if isinstance(obj, dict) and _TENSOR_KEY in obj:
            tensor = obj[_TENSOR_KEY]
            meta = obj.get("meta")
        elif isinstance(obj, torch.Tensor):
            tensor, meta = obj, None
        else:
            raise ValueError(
                "unrecognized param-batch file: expected a 2-D tensor or a dict "
                "with a 'params' tensor"
            )
    if meta and isinstance(meta.get("param_names"), str):
        meta = {**meta, "param_names": json.loads(meta["param_names"])}
    return tensor, meta
