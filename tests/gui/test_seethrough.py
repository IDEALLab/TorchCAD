"""Tests for see-through and hidden bodies: the opacity rule and the right-click body pick (off screen)."""

import pytest

from torchcad.gui.seethrough import (
    HIDDEN,
    SEE_THROUGH,
    SEE_THROUGH_OPACITY,
    SOLID,
    body_opacity,
    pick_body,
)


def test_opacity_rule():
    assert body_opacity(SOLID, 0.6) == 0.6
    assert body_opacity(SEE_THROUGH, 1.0) == SEE_THROUGH_OPACITY
    assert body_opacity(SEE_THROUGH, 0.05) == 0.05  # a fainter view stays fainter


@pytest.fixture
def two_boxes():
    """A front box (z = 1) in front of a back box (z = -1), seen from +z, both under the window center."""
    pv = pytest.importorskip("pyvista")
    plotter = pv.Plotter(off_screen=True, window_size=(200, 200))
    plotter.add_mesh(pv.Cube(center=(0, 0, 1)), name="front")
    plotter.add_mesh(pv.Cube(center=(0, 0, -1)), name="back")
    plotter.camera_position = "xy"
    plotter.render()
    yield plotter
    plotter.close()


def test_pick_nearest_solid(two_boxes):
    assert pick_body(two_boxes, ["front", "back"], {}, 100, 100) == "front"


def test_see_through_body_does_not_block(two_boxes):
    looks = {"front": SEE_THROUGH}
    assert pick_body(two_boxes, ["front", "back"], looks, 100, 100) == "back"


def test_see_through_body_picked_when_alone(two_boxes):
    looks = {"front": SEE_THROUGH, "back": SEE_THROUGH}
    assert pick_body(two_boxes, ["front", "back"], looks, 100, 100) == "front"


def test_hidden_body_never_picked(two_boxes):
    # the GUI hides a HIDDEN body this way
    two_boxes.actors["front"].SetVisibility(False)
    looks = {"front": HIDDEN}
    assert pick_body(two_boxes, ["front", "back"], looks, 100, 100) == "back"


def test_miss(two_boxes):
    assert pick_body(two_boxes, ["front", "back"], {}, 2, 2) is None
