"""Tests for sdf_containment() — is a body fully inside a container, and by how much.

Containment reduces to ``sdf_intersection_min(body, complement(container))``:
``value >= 0`` ⟹ contained (clearance to the wall), ``value < 0`` ⟹ protrudes by
roughly ``-value``. The search box is given in the body's frame and translated by
the body's pose, so it follows the body.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad.measure.intersection import (
    ContainmentResult,
    sdf_containment,
)
from torchcad.stdlib import box


def _box(size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0), batch=1):
    return box(
        size=torch.tensor([list(size)] * batch),
        center=torch.tensor([list(center)] * batch),
    )


# A snug local search box for a unit-ish body: half-extent ~0.6 around the origin.
_LOCAL_LO = torch.tensor([-0.6, -0.6, -0.6])
_LOCAL_HI = torch.tensor([0.6, 0.6, 0.6])


class TestContainmentSign:
    """Sign of the clearance is the load-bearing property."""

    @pytest.mark.slow
    def test_fully_inside_is_positive(self):
        container = _box(size=(2.0, 2.0, 2.0))
        body = _box(size=(0.4, 0.4, 0.4))  # centered, well inside
        res = sdf_containment(
            body,
            container,
            _LOCAL_LO,
            _LOCAL_HI,
            translation=torch.tensor([[0.0, 0.0, 0.0]]),
            mode="hard",
            grid_size=5,
        )
        assert res.value.item() > 0.0

    def test_pokes_out_one_face_is_negative(self):
        container = _box(size=(2.0, 2.0, 2.0))
        # Body half-extent 0.2; centered at x=0.95 -> reaches x=1.15, 0.15 past wall.
        tx = torch.tensor([[0.95, 0.0, 0.0]])
        body = box(size=torch.tensor([[0.4, 0.4, 0.4]]), center=tx)
        res = sdf_containment(
            body,
            container,
            _LOCAL_LO,
            _LOCAL_HI,
            translation=tx,
            mode="hard",
            grid_size=5,
        )
        assert res.value.item() < 0.0

    def test_fully_outside_is_strongly_negative(self):
        container = _box(size=(2.0, 2.0, 2.0))
        # Body entirely outside the container, off to +x.
        tx = torch.tensor([[3.0, 0.0, 0.0]])
        body = box(size=torch.tensor([[0.4, 0.4, 0.4]]), center=tx)
        res = sdf_containment(
            body,
            container,
            _LOCAL_LO,
            _LOCAL_HI,
            translation=tx,
            mode="hard",
            grid_size=5,
        )
        # Deep penetration into the (unbounded) complement; the body interior is
        # entirely outside, so the value is roughly minus the body's own depth.
        assert res.value.item() < -0.1

    def test_unbounded_complement_no_far_field_hole(self):
        """A body far past the container is still caught (complement is unbounded).

        This is the reward-hack the feature fixes: a finite keep-out box would let
        the body park just outside it and read 'feasible'. The internal complement
        extends to infinity, so the local search box (which follows the body) always
        samples the protrusion.
        """
        container = _box(size=(2.0, 2.0, 2.0))
        tx = torch.tensor([[50.0, 0.0, 0.0]])
        body = box(size=torch.tensor([[0.4, 0.4, 0.4]]), center=tx)
        res = sdf_containment(
            body,
            container,
            _LOCAL_LO,
            _LOCAL_HI,
            translation=tx,
            mode="hard",
            grid_size=5,
        )
        assert res.value.item() < 0.0


class TestContainmentBatch:
    """Per-design translation drives a per-design search box."""

    def test_per_batch_translation(self):
        B = 2
        container = _box(size=(2.0, 2.0, 2.0), batch=B)
        # design 0 centered (inside); design 1 pokes out +x.
        tx = torch.tensor([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0]])
        body = box(size=torch.tensor([[0.4, 0.4, 0.4]] * B), center=tx)
        res = sdf_containment(
            body,
            container,
            _LOCAL_LO,
            _LOCAL_HI,
            translation=tx,
            mode="hard",
            grid_size=5,
        )
        assert res.value.shape == (B,)
        assert res.value[0].item() > 0.0  # contained
        assert res.value[1].item() < 0.0  # protrudes


class TestContainmentModes:
    def test_hybrid_value_equals_hard(self):
        container = _box(size=(2.0, 2.0, 2.0))
        tx = torch.tensor([[0.95, 0.0, 0.0]])
        body = box(size=torch.tensor([[0.4, 0.4, 0.4]]), center=tx)
        hard = sdf_containment(
            body,
            container,
            _LOCAL_LO,
            _LOCAL_HI,
            translation=tx,
            mode="hard",
            grid_size=5,
        )
        hybrid = sdf_containment(
            body,
            container,
            _LOCAL_LO,
            _LOCAL_HI,
            translation=tx,
            mode="hybrid",
            grid_size=5,
        )
        assert torch.allclose(hybrid.value, hard.value, atol=1e-5)

    def test_returns_containment_result(self):
        container = _box(size=(2.0, 2.0, 2.0))
        body = _box(size=(0.4, 0.4, 0.4))
        res = sdf_containment(
            body,
            container,
            _LOCAL_LO,
            _LOCAL_HI,
            translation=torch.tensor([[0.0, 0.0, 0.0]]),
            mode="hard",
        )
        assert isinstance(res, ContainmentResult)
        assert res.point.shape == (1, 3)
        assert res.value.shape == (1,)
        assert res.converged.shape == (1,)


class TestContainmentGradient:
    def test_grad_flows_to_body_size(self):
        # Growing the body reduces clearance -> d(value)/d(size) < 0.
        size = torch.tensor([[0.4, 0.4, 0.4]], requires_grad=True)
        tx = torch.tensor([[0.0, 0.0, 0.0]])
        body = box(size=size, center=tx)
        container = _box(size=(2.0, 2.0, 2.0))
        res = sdf_containment(
            body,
            container,
            _LOCAL_LO,
            _LOCAL_HI,
            translation=tx,
            mode="hybrid",
            grid_size=5,
        )
        res.value.sum().backward()
        assert size.grad is not None and (size.grad <= 0).all()


class TestContainmentValidation:
    def test_missing_mode_raises(self):
        container = _box(size=(2.0, 2.0, 2.0))
        body = _box(size=(0.4, 0.4, 0.4))
        with pytest.raises(ValueError, match=r"mode"):
            sdf_containment(
                body,
                container,
                _LOCAL_LO,
                _LOCAL_HI,
                translation=torch.tensor([[0.0, 0.0, 0.0]]),
            )

    def test_bad_local_bounds_raises(self):
        container = _box(size=(2.0, 2.0, 2.0))
        body = _box(size=(0.4, 0.4, 0.4))
        with pytest.raises(ValueError, match=r"local_bounds"):
            sdf_containment(
                body,
                container,
                torch.zeros(2),
                torch.ones(3),
                translation=torch.tensor([[0.0, 0.0, 0.0]]),
                mode="hard",
            )

    def test_bad_translation_raises(self):
        container = _box(size=(2.0, 2.0, 2.0))
        body = _box(size=(0.4, 0.4, 0.4))
        with pytest.raises(ValueError, match=r"translation"):
            sdf_containment(
                body,
                container,
                _LOCAL_LO,
                _LOCAL_HI,
                translation=torch.zeros(2),
                mode="hard",
            )

    def test_translation_1d_accepted(self):
        container = _box(size=(2.0, 2.0, 2.0))
        body = _box(size=(0.4, 0.4, 0.4))
        res = sdf_containment(
            body,
            container,
            _LOCAL_LO,
            _LOCAL_HI,
            translation=torch.tensor([0.0, 0.0, 0.0]),
            mode="hard",
        )
        assert res.value.shape == (1,)
