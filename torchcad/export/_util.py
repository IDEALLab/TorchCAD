"""Shared helpers for mesh export."""

import numpy as np


def as_numpy(array) -> np.ndarray:
    """Normalize a vertex/face array to a detached NumPy array.

    Accepts either a ``torch.Tensor`` (e.g. straight from ``prog.mesh()``) or
    anything array-like (e.g. the NumPy arrays the GUI caches). Tensors are
    detached and moved to CPU first so a live autograd graph never blocks the
    conversion.

    Args:
        array: A ``torch.Tensor`` or array-like of mesh data.

    Returns:
        A NumPy array view/copy of the data.
    """
    detach = getattr(array, "detach", None)
    if detach is not None:
        return detach().cpu().numpy()
    return np.asarray(array)
