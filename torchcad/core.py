"""
Core Shape Class

The Shape class wraps an SDF (Signed Distance Function) callable and provides
methods for mesh extraction and visualization. Supports batched parameters
for parallel evaluation of multiple shape variants.
"""

import contextvars
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .frames import Affine
    from .measure.moments import MassOverride
    from .mesh import MeshTimer

Backend = Literal["octree", "sparse-dmc"]

# Hook for named node calls (used by torchcad.compiler to record node outputs, "taps").
# If set, Shape.__call__ of a named shape returns hook(shape, points, Shape._eval), and the hook
# must return Shape._eval(shape, points) unchanged. Unset (default): one context-var read per call.
node_call_hook: contextvars.ContextVar[Callable[..., Tensor] | None] = (
    contextvars.ContextVar("node_call_hook", default=None)
)
# Hook for building a named node (torchcad.compiler incremental trace). If set, CADProgram builds a named node
# as hook(program, name, shapes_config, build), and build(program, name, shapes_config) is the plain build.
build_hook: contextvars.ContextVar[Callable[..., "Shape"] | None] = (
    contextvars.ContextVar("build_hook", default=None)
)
# Hook for program-level caches built while building nodes (workplanes, curves): hook(program, kind, build).
cache_hook: contextvars.ContextVar[Callable[..., dict] | None] = contextvars.ContextVar(
    "cache_hook", default=None
)

# True while taps are recorded (torchcad.compiler.taps.record). An op whose faces cost extra work (fillet) then calls
# them as named nodes too. Else it computes only its value.
recording_taps: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "recording_taps", default=False
)


@dataclass(frozen=True)
class FilletTap:
    """What a named node that a fillet calls holds. The faces are paths below the fillet node.

    Attributes:
        role: "face": the field of the round face, > 0 outside. "side": > 0 on the ball's side of the seam at
            `touch`. "clash": > 0 where an outside and an inside edge overlap: the surface there is a mix of both that
            no face describes. "margin": see taps.fillet_margins (of a round face, or of the unit `faces[0]`: a face or a node
            the fillet cannot look into). "lost": the part of a unit's margin that comes from round edges. "value": the
            fillet's own value again, so that a recorder that does not read it can skip its work.
        faces: The faces the ball touches (sorted), or the unit. Empty for "clash" and "value".
        touch: Role "side": the touched face that the ball leaves there.
        beyond: Role "side": what lies past the seam: the other face (an edge), or the round edge of these two (a
            corner).
    """

    role: str
    faces: tuple[str, ...]
    touch: str | None = None
    beyond: tuple[str, ...] = ()


@dataclass
class TapInfo:
    """What named-node recording (torchcad.compiler.taps) reads off a Shape. A Shape without it is a plain node.

    Attributes:
        face: Kind of face ("flat", "axial", "freeform"; a 2D edge: "straight", "round", "free"; a blend strip: "blend"; a round edge:
            "fillet") if the Shape is one face of a primitive or op (e.g. a box's top, an extrude's start cap).
        kind: For a named node inside a primitive or op (e.g. a revolve's swept profile): how its value comes
            from its named children ("min", "max", "select", "loft_side", "blend_cubic", "blend_exp").
        is_min: kind "select" only: [B] bool, True where the node is a min of its children, else a max.
        radius: Blend kinds only: [B] blend radius.
        similarity: A transform whose point_map keeps angles for all params (translate, rotate, mirror, uniform
            scale): it keeps round faces round.
        axis: A node that declares the axis of its round faces (a circle, a revolve): () -> (point [B, 3],
            direction [B, 3]) in the points this Shape receives. Mapped to the world by taps.face_axis.
        axis_index: The coordinate axis (0, 1, 2) that axis runs along, known when the Shape is built. Of a flat face:
            the axis of its normal. Of a rotate around a coordinate axis: that axis.
        outward: Of a flat face with an axis_index: 1.0 or -1.0, its normal's direction along that axis. None if it
            depends on the parameters.
        fillet: Nodes that a fillet calls only: what they hold.
    """

    face: str | None = None
    kind: str | None = None
    is_min: Tensor | None = None
    radius: Tensor | None = None
    similarity: bool = False
    axis: Callable[[], tuple[Tensor, Tensor]] | None = None
    axis_index: int | None = None
    outward: float | None = None
    fillet: FilletTap | None = None


class Shape:
    """
    Wraps an SDF function that supports batched parameters.

    The SDF function signature is: sdf_fn(points: [B, N, 3]) -> [B, N]
    - __call__ auto-unsqueezes [N, 3] -> [1, N, 3] for convenience
    - Output is always [B, N] (B parameter batches × N points)

    Attributes:
        sdf_fn: The SDF function that computes signed distances
        batch_size: None for unbatched, int for batched parameters
        plane: For 2D shapes, the plane they lie in ('xy', 'xz', 'yz'). None for 3D shapes.
        is_neural: True if this shape uses a neural network SDF. Used to emit CSG warnings.
    """

    def __init__(
        self,
        sdf_fn: Callable[[Tensor], Tensor],
        batch_size: int | None = None,
        plane: str | None = None,
        is_neural: bool = False,
        workplane=None,
        device: str | torch.device | None = None,
        datums: "dict | None" = None,
        name: str | None = None,
        tap_info: TapInfo | None = None,
        face: str | None = None,
    ):
        """
        Initialize a Shape with an SDF function.

        Args:
            sdf_fn: Function that takes points [B, N, 3] and returns distances [B, N]
            batch_size: None for unbatched, int for batched parameters
            plane: For 2D shapes, the plane they lie in ('xy', 'xz', 'yz'). None for 3D.
            is_neural: True if this shape uses a neural network SDF (default: False)
            workplane: Optional Workplane used to create this shape (e.g. from bezier_halfplane).
            device: Device where this shape's parameter tensors live. If set,
                    __call__ moves query points to this device before evaluation, and the
                    distances back to the device of the points.
            datums: Optional dict of named Datum frames (e.g. Ports) that ride
                    alongside this shape. Pure annotations -- never read by sdf_fn,
                    meshing, autograd, or batching. Default: empty dict.
            name: Optional node name, tagged by the program builder. Used by
                  merge_datums to namespace child datums (e.g. 'motor.power_out').
            tap_info: What taps read off this Shape (TapInfo), None for a plain node.
            face: Short for tap_info=TapInfo(face=face) (cst.py and wing.py still use it).
        """
        self.sdf_fn = sdf_fn
        self.batch_size = batch_size
        self.plane = plane
        self.is_neural = is_neural
        self.workplane = workplane
        self.device: torch.device | None = (
            torch.device(device) if device is not None else None
        )
        self.datums: dict = datums or {}
        self.name: str | None = name
        if face is not None:
            assert tap_info is None, "give face or tap_info, not both"
            tap_info = TapInfo(face=face)
        self.tap_info: TapInfo | None = tap_info
        # Transforms: the map from this Shape's points to its child's points, made fresh from
        # the params on each call (torchcad.frames.Affine). None: not a transform.
        self.point_map: Callable[[], Affine] | None = None
        # The op or primitive that made this Shape ("union", "box", ...) and its input Shapes, set by
        # @loadable_shape. None: made in another way. Read by torchcad.stdlib.face_tree.
        self.op: str | None = None
        self.inputs: tuple[Shape, ...] = ()
        # SDF-invariant extras some builders attach (e.g. cable_path exposes its
        # sampled centerline). Dynamically set and never read by the SDF, so Any.
        self.centerline: Any = None
        self.centerline_points: Any = None
        # Mass-properties metadata the program builder attaches at the declaring
        # node (CADProgram._build_single_shape); never read by the SDF.
        self.density: float | None = None
        self.mass_override: MassOverride | None = None

    def __call__(self, points: Tensor) -> Tensor:
        """
        Evaluate SDF at given points.

        Args:
            points: [N, 3] or [B, N, 3] tensor of 3D points to evaluate

        Returns:
            [B, N] tensor of signed distances
        """
        hook = node_call_hook.get()
        if hook is not None and self.name is not None:
            return hook(self, points, Shape._eval)
        return self._eval(points)

    def _eval(self, points: Tensor) -> Tensor:
        """Evaluate the SDF (Shape.__call__ without the node call hook).

        Args:
            points: [N, 3] or [B, N, 3] tensor of 3D points

        Returns:
            [B, N] tensor of signed distances
        """
        if points.dim() == 2:
            points = points.unsqueeze(0)  # [N, 3] -> [1, N, 3]
        if self.device is not None and points.device != self.device:
            return self.sdf_fn(points.to(self.device)).to(points.device)
        return self.sdf_fn(points)

    def get_mesh(
        self,
        xyz_min: tuple[float, float, float],
        xyz_max: tuple[float, float, float],
        resolution: int | None = None,
        mesher: Backend | None = None,
        device: str | torch.device | None = None,
        timer: "MeshTimer | None" = None,
        spacing: float | None = None,
        surface: str | None = None,
    ):
        """
        Extract mesh using specified mesher.

        Args:
            xyz_min: Bounding box minimum corner
            xyz_max: Bounding box maximum corner
            resolution: Grid resolution (default 64 if spacing is also None)
            mesher: 'octree' (default) or 'sparse-dmc'
            device: Torch device for grid/SDF evaluation (default: shape's device or CPU)
            timer: Optional MeshTimer for phase profiling (sparse-dmc only)
            spacing: Cell size in model units instead of resolution
            surface: octree only: 'dmc' or 'dc' (None: 'dc')

        Returns:
            MeshResult with lists of per-batch tensors

        Raises:
            ValueError: If mesher is unknown, or an option is given that it does not use
        """
        from .mesh import sdf_to_mesh

        # Resolve device: explicit arg > shape's device > None (let backend decide)
        mesh_device = device if device is not None else self.device

        if resolution is None and spacing is None:
            resolution = 64
        return sdf_to_mesh(
            self,
            xyz_min,
            xyz_max,
            resolution,
            mesher=mesher,
            batch_size=self.batch_size,
            device=torch.device(mesh_device)
            if isinstance(mesh_device, str)
            else mesh_device,
            timer=timer,
            spacing=spacing,
            surface=surface,
        )

    def get_volume_mesh(
        self,
        xyz_min: tuple[float, float, float],
        xyz_max: tuple[float, float, float],
        spacing: float | None = None,
        device: str | torch.device | None = None,
        resolution: int | None = None,
    ):
        """
        Extract a tet mesh by isosurface stuffing.

        Args:
            xyz_min: Bounding box minimum corner. Lattice planes lie at xyz_min + k * spacing.
            xyz_max: Bounding box maximum corner
            spacing: Lattice spacing (tet size), or None if resolution is given
            device: Torch device for SDF evaluation (default: shape's device or CPU)
            resolution: Cells across the largest extent, or None if spacing is given

        Returns:
            VolumeMeshResult with lists of per-batch tensors
        """
        mesh_device = device if device is not None else self.device

        from .mesh import sdf_to_volume_mesh

        return sdf_to_volume_mesh(
            self,
            xyz_min,
            xyz_max,
            spacing,
            batch_size=self.batch_size,
            device=torch.device(mesh_device)
            if isinstance(mesh_device, str)
            else mesh_device,
            resolution=resolution,
        )

    def get_point_cloud(
        self,
        xyz_min: tuple[float, float, float],
        xyz_max: tuple[float, float, float],
        resolution: int | None = None,
        spacing: float | None = None,
        snap_steps: int = 1,
        uniform: bool = True,
        generator: torch.Generator | None = None,
        device: str | torch.device | None = None,
    ):
        """
        Sample points on the surface, about one per spacing^2 of area. Differentiable.

        Args:
            xyz_min: Bounding box minimum corner. The grid is anchored here.
            xyz_max: Bounding box maximum corner
            resolution: Cells across the largest extent, or None if spacing is given
            spacing: Cell size in model units, or None if resolution is given
            snap_steps: Snap cycles of one move and one field call (at least 1; 3 reaches float32 precision)
            uniform: If True, subsample to about uniform density for all face orientations
            generator: Random generator for the subsampling
            device: Torch device for SDF evaluation (default: shape's device or CPU)

        Returns:
            PointCloudResult with lists of per-batch tensors
        """
        sample_device = device if device is not None else self.device

        from .mesh import sdf_to_point_cloud

        return sdf_to_point_cloud(
            self,
            xyz_min,
            xyz_max,
            resolution,
            spacing,
            batch_size=self.batch_size,
            snap_steps=snap_steps,
            uniform=uniform,
            generator=generator,
            device=torch.device(sample_device)
            if isinstance(sample_device, str)
            else sample_device,
        )

    def show(
        self,
        xyz_min: tuple[float, float, float],
        xyz_max: tuple[float, float, float],
        resolution: int = 64,
        mesher: Backend | None = None,
        origin: bool = True,
    ):
        """
        Extract mesh and display it using PyVista.

        This is a convenience method that combines mesh extraction and visualization.

        Args:
            xyz_min: Bounding box minimum corner (x, y, z)
            xyz_max: Bounding box maximum corner (x, y, z)
            resolution: Grid resolution (default 64)
            mesher: 'octree' (default) or 'sparse-dmc'
            origin: If True, show origin reference planes (default: True)

        Returns:
            PyVista plotter object
        """
        from .render.pyvista import render_shape

        return render_shape(
            self, xyz_min, xyz_max, resolution, mesher=mesher, origin=origin
        )

    def __repr__(self) -> str:
        parts = []
        if self.batch_size is not None:
            parts.append(f"batch_size={self.batch_size}")
        if self.plane is not None:
            parts.append(f"plane='{self.plane}'")
        if self.is_neural:
            parts.append("neural=True")
        if self.device is not None:
            parts.append(f"device={self.device}")
        if parts:
            return f"<Shape ({', '.join(parts)})>"
        return "<Shape (unbatched)>"
