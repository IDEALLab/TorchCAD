from dataclasses import dataclass


@dataclass(frozen=True)
class PlaneInfo:
    """Plane definition."""

    grid_axes: tuple[int, int]
    normal_axis: int
    normal_vec: tuple[int, int, int]


PLANE_INFO = {
    "xy": PlaneInfo(grid_axes=(0, 1), normal_axis=2, normal_vec=(0, 0, 1)),
    "xz": PlaneInfo(grid_axes=(0, 2), normal_axis=1, normal_vec=(0, 1, 0)),
    "yz": PlaneInfo(grid_axes=(1, 2), normal_axis=0, normal_vec=(1, 0, 0)),
}
