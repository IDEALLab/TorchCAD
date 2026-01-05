"""The Seat rows' slope for a param that moves both the part's own face and its translate (as the lidar's
rx_block_230_y_half: in the block's primitive and in its datum offset). The seeds are snapped on the part and
detached, so they must still move with the face (face.follow), or the slope sees only the translate.

The front and left faces also slide along themselves (the box's z extent moves with d): their seeds on an edge or at
a corner must follow that edge or corner, or the edge gap, corner gap and exists rows miss that slope.
"""

import pytest
import torch

from tests.constraints import scenes
from torchcad.program import CADProgram

H = 1e-2  # the rows are linear in d here; a smaller step sees the seed grid's picks change
PLANE_ROWS = slice(0, 3)  # Seat's primary rows: gap, turn_1, turn_2
# edge gap, corner gap, exists of the secondary and tertiary pairs
SLIDING_ROWS = [3, 5, 7, 8]


def lifted(twice: bool) -> dict:
    """seat.yaml's box b, its bottom at z = d (twice: 2 d) in b_shape and lifted by -d before the pose: the bottom
    stays at 0 in b's frame (slope 0), or ends at +d."""
    config = scenes.load("seat")
    shapes = config["shapes"]
    k = 2 if twice else 1
    shapes["b_shape"]["center"] = [0.4, 0.25, f"0.15 + {k} * $d"]
    shapes["lifted_b"] = {
        "type": "translate",
        "shape": "b_shape",
        "offset": [0, 0, "0 - $d"],
    }
    shapes["turned_b"]["shape"] = "lifted_b"
    config["params"]["d"] = 0.05
    return config


def rows(config: dict, d: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The Seat's equalities and inequalities of the one design (R,), with the graph to the param d."""
    params = scenes.params(config, {"d": d})
    (residual, *_) = (
        CADProgram(config, params).evaluate_constraints().values()
    )  # then within bounds
    return torch.cat([residual.equalities, residual.inequalities], dim=-1)[0], params[
        "d"
    ]


def slopes(twice: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Autograd and central FD slopes of every row to d. FD not under no_grad: the seed searches need autograd."""
    config = lifted(twice)
    value, d = rows(config, 0.05)
    slope = torch.stack(
        [torch.autograd.grad(row, d, retain_graph=True)[0].sum() for row in value]
    )
    finite = (rows(config, 0.05 + H)[0] - rows(config, 0.05 - H)[0]).detach() / (2 * H)
    return slope, finite


@pytest.mark.parametrize("twice", [False, True])
def test_plane_rows_follow_the_face(twice):
    slope, finite = slopes(twice)
    if twice:
        assert finite[0] > 0.5  # the bottom ends at +d: the gap grows by about d
    else:
        assert finite[0].abs() < 1e-9  # face and translate cancel
    torch.testing.assert_close(
        slope[PLANE_ROWS], finite[PLANE_ROWS], atol=1e-7, rtol=1e-6
    )


def test_sliding_faces_follow_the_face():
    slope, finite = slopes(twice=True)
    torch.testing.assert_close(
        slope[SLIDING_ROWS], finite[SLIDING_ROWS], atol=1e-7, rtol=1e-6
    )


def test_rows_same_under_no_grad():
    """The seed searches differentiate the fields in the points: under an outer no_grad they must still
    (utils.autodiff.value_and_gradient), so the rows are the same as with the graph."""
    config = lifted(twice=True)
    with_graph = rows(config, 0.05)[0].detach()
    with torch.no_grad():
        without = rows(config, 0.05)[0]
    torch.testing.assert_close(without, with_graph, atol=0, rtol=0)
