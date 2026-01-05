"""Frames: where a node of a program sits, as an exact affine map from world points to the node's own points.

Transforms (translate, rotate, mirror, scale) declare the map they apply to points before their child sees them
(Shape.point_map). frame(prog, path) composes these maps from the body down to a node. CSG nodes pass points
through unchanged. A node whose points are not an affine image of the world points raises.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

FRAME_TOLERANCE = 1e-5  # relative: how far the composed map may miss the points a node really receives


@dataclass
class Affine:
    """points -> points @ matrix^T + offset, one map per design.

    Attributes:
        matrix: [B, 3, 3].
        offset: [B, 3].
    """

    matrix: Tensor
    offset: Tensor

    def apply(self, points: Tensor) -> Tensor:
        """Map points [B, N, 3] (or [N, 3], shared by all designs). Returns [B, N, 3], in the wider float type."""
        dtype = torch.promote_types(points.dtype, self.matrix.dtype)
        return (
            points.to(dtype) @ self.matrix.to(dtype).transpose(-1, -2)
            + self.offset.to(dtype)[:, None, :]
        )

    def then(self, other: "Affine") -> "Affine":
        """This map first, then `other`. In the wider float type of the two (YAML literals are float32, params may be
        float64)."""
        dtype = torch.promote_types(self.matrix.dtype, other.matrix.dtype)
        matrix = other.matrix.to(dtype)
        return Affine(
            matrix @ self.matrix.to(dtype),
            (matrix @ self.offset.to(dtype)[..., None])[..., 0]
            + other.offset.to(dtype),
        )

    def inverse(self) -> "Affine":
        """The map back."""
        inverse = torch.linalg.inv(self.matrix)
        return Affine(inverse, -(inverse @ self.offset[..., None])[..., 0])


def identity(batch_size: int, like: Tensor) -> Affine:
    """The map that changes nothing, for batch_size designs, in like's dtype and device."""
    eye = torch.eye(3, dtype=like.dtype, device=like.device).expand(batch_size, 3, 3)
    return Affine(eye, torch.zeros(batch_size, 3, dtype=like.dtype, device=like.device))


def frame(prog, path: str, check_points: Tensor | None = None) -> Affine:
    """World points -> the points node `path` receives, per design: the composed point maps from its body down.

    Args:
        prog: CADProgram.
        path: Node path or unique name (as for taps), e.g. "a/turned_a/box_a".
        check_points: [N, 3] world points for the check that the map is exact. Default: the program's bounds corners.

    Returns:
        Affine with the program's batch size.

    Raises:
        ValueError: An op on the way changes points in a way that is not this affine map.
    """
    from torchcad.compiler import taps

    points = bounds_corners(prog) if check_points is None else check_points
    with taps.record(prog) as recorder:
        taps.body_outputs(prog, points, {})
    table = taps.NodeTable(recorder.nodes)
    target = table.resolve(path)
    received = recorder.inputs[target]  # [B, N, 3]
    result = compose_frame(table, recorder.objects, target, received.shape[0], received)
    check_frame(result, points, received, target)
    return result


def compose_frame(
    table, objects: dict, path: str, designs: int, like: Tensor
) -> Affine:
    """The point maps from node `path`'s body down to it, composed: world points -> the points it receives.

    Args:
        table: The taps.NodeTable of a walk.
        objects: Path -> the Shape called there.
        path: The node.
        designs: Batch size of the map.
        like: A tensor in the dtype and device of its start.
    """
    chain = []  # from the body down to the node's parent
    node = table.nodes[path].parent
    while node is not None:
        chain.append(node)
        node = table.nodes[node].parent
    result = identity(designs, like)
    for node in reversed(chain):
        point_map = objects[node].point_map
        if point_map is not None:
            result = result.then(point_map())
    return result


def check_frame(result: Affine, points: Tensor, received: Tensor, path: str) -> None:
    """Raise a ValueError if the map takes the walk's points somewhere else than what node `path` received."""
    error = (result.apply(points) - received).abs().max()
    scale = received.abs().max().clamp(min=1.0)
    if error > FRAME_TOLERANCE * scale:
        raise ValueError(
            f"frame of {path!r}: an op on the way from its body changes points in a non-affine way "
            f"(off by {error.item():.3g}). Only translate, rotate, mirror, scale and CSG nodes have frames."
        )


def bounds_corners(prog, dtype: torch.dtype = torch.float32) -> Tensor:
    """The 8 corners of the program's bounds, [8, 3], on the program's device."""
    (x0, y0, z0), (x1, y1, z1) = prog.xyz_min, prog.xyz_max
    return torch.tensor(
        [[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)],
        dtype=dtype,
        device=prog.device,
    )
