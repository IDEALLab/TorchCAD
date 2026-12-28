"""Lowering of point_gradient (torchcad.utils.point_gradient): the gradient of a field by forward mode on the tape.

The field runs once between torchcad::grad_begin(points) and torchcad::grad_end(points, value). grad_begin gives each
coordinate an id instruction of its own. grad_end walks over the instructions emitted since then and emits their
tangents (ops.OPS[...].jvp) for the three point directions, as ad.forward does for a whole tape. The tangents are
normal instructions: reverse mode on the tape gives the derivatives of the gradient.
"""

import numpy as np

from torchcad.compiler.ir import TapeBuilder
from torchcad.compiler.ops import INPUT_OPS, OPS


def begin(b: TapeBuilder, node, points: np.ndarray) -> np.ndarray:
    """An id instruction per coordinate: the variables of the gradient."""
    copy = np.empty(points.shape, dtype=object)
    for pos in np.ndindex(points.shape):
        copy[pos] = b.emit("id", points[pos])
    return copy


def end(b: TapeBuilder, node, points: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Emit d value / d points.

    Args:
        b: Builder.
        node: The grad_end node.
        points: What begin returned, shape [1, 1, 3].
        value: Lowered field value, shape [1, 1].

    Returns:
        Lowered gradient, shape [1, 1, 3].

    Raises:
        NotImplementedError: An op of the field has no tangent rule (the program then runs eager).
    """
    first, stop = min(points.flat), len(b.instrs)
    gradient = np.empty(points.shape, dtype=object)
    for axis in range(3):
        tangents = {int(k): b.const(1.0) for k in points[..., axis].flat}
        for k in range(first, stop):
            tangent = _tangent(b, k, tangents)
            if tangent is not None:
                tangents[k] = tangent
        for pos in np.ndindex(value.shape):
            k = tangents.get(value[pos])
            gradient[(*pos, axis)] = b.const(0.0) if k is None else k
    return gradient


def _tangent(b: TapeBuilder, k: int, tangents: dict[int, int]) -> int | None:
    """Tangent of instruction k from the tangents of its args, None if it is zero."""
    ins = b.instrs[k]
    args = tuple(tangents.get(a) for a in ins.args)
    if ins.op in INPUT_OPS or all(t is None for t in args):
        return None
    rule = OPS[ins.op].jvp
    if rule is None:
        raise NotImplementedError(f"no tangent rule for op {ins.op!r}")
    return rule(b.emit, ins.args, ins.imm, k, args)
