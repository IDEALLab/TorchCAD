"""Tests for the lazy `MassDatum` chain (audit item 1).

`MassDatum` used to eagerly probe/compose an `(A, t)` affine at BUILD time
(cached inside `CADProgram._build_shapes()`), which meant: (a) an in-place
mutation of a pose-param tensor after the shape was built moved the SDF
(re-evaluated live) but NOT the cached mass affine -- silently inconsistent;
(b) a nonlinear op (rotate) baked one particular forward pass's graph into
`A`/`t`, so a second full backward through the same cached datum hit a
"graph freed" autograd error; (c) the identity seed tensors were always
fp32, so a float64 pose param crashed or silently downcast.

`MassDatum` now stores the CHAIN of `(point_map, vec_map)` pairs instead;
`resolve(batch_size, device)` probes-and-composes fresh on every call (see
`torchcad/measure/moments.py`). `CADProgram.mass_properties()` calls
`resolve()` per part per invocation.

Classes:
    TestInPlaceMutation  — dx[:] = ... (no_grad) on ONE instance -> CG
                            follows on the next mass_properties() call.
    TestDoubleBackward   — a nonlinear op (rotate) pose param backward'd
                            TWICE on one instance, both succeed correctly.
    TestOptimizerLoop    — SGD loop converges; mesh built at most once for
                            the density part, zero times for a fully
                            specified override part.
    TestFloat64PoseParam — a float64 pose param yields a consistent-dtype
                            report, no crash.
"""

import math

import pytest
import torch

from torchcad import CADProgram
from torchcad.core import Shape


def _bounds(resolution=48, batch_size=1, half_extent=4.0):
    return {
        "x": [-half_extent, half_extent],
        "y": [-half_extent, half_extent],
        "z": [-half_extent, half_extent],
        "resolution": resolution,
        "batch_size": batch_size,
    }


def _config(shapes, output, params=None, **bounds_kwargs):
    return {
        "name": "mass_datum_chain_test",
        "bounds": _bounds(**bounds_kwargs),
        "shapes": shapes,
        "output": output,
    }


def _prog(shapes, output, params=None, **bounds_kwargs):
    cfg = _config(shapes, output=output, **bounds_kwargs)
    return CADProgram(cfg, dict(params or {}))


def _counted_get_mesh(monkeypatch):
    """Monkeypatch Shape.get_mesh to count real mesh builds; returns a dict
    counter (`calls["n"]`)."""
    calls = {"n": 0}
    orig_get_mesh = Shape.get_mesh

    def counted(self, *a, **kw):
        calls["n"] += 1
        return orig_get_mesh(self, *a, **kw)

    monkeypatch.setattr(Shape, "get_mesh", counted)
    return calls


# ─── TestInPlaceMutation ─────────────────────────────────────────────────────


class TestInPlaceMutation:
    def test_dx_mutation_moves_cg_on_next_call(self):
        # offset is a WHOLE-tensor param ("$dx", not embedded in a list) so
        # its object identity survives substitute_params/tensorify_shape_def
        # unchanged -- translate()'s closures reference `dx` itself, not a
        # copy, so an in-place mutation is visible on the next call.
        dx = torch.zeros(1, 3)
        shapes = {
            "motor": {
                "type": "sphere",
                "radius": 0.3,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "moved": {"type": "translate", "shape": "motor", "offset": "$dx"},
        }
        prog = _prog(shapes, output="moved", params={"dx": dx})

        report1 = prog.mass_properties(mesher="sparse-dmc", resolution=32)
        cg1 = report1.total_cg[0].clone()

        with torch.no_grad():
            dx[:] = torch.tensor([[2.0, 0.5, -0.3]])

        report2 = prog.mass_properties(mesher="sparse-dmc", resolution=32)
        cg2 = report2.total_cg[0]

        assert not torch.allclose(cg1, cg2)
        assert torch.allclose(cg2 - cg1, torch.tensor([2.0, 0.5, -0.3]), atol=5e-2)


# ─── TestDoubleBackward ───────────────────────────────────────────────────────


class TestDoubleBackward:
    def test_rotate_pose_param_two_full_backward_cycles(self):
        # rotate is NONLINEAR in its angle param (cos/sin) -- the old eager
        # design cached one probed graph at build time, so a second full
        # backward through it hit "Trying to backward through the graph a
        # second time" unless retain_graph=True was threaded everywhere.
        # Lazy resolve() gives every mass_properties() call its own graph.
        theta = torch.tensor([[10.0]], requires_grad=True)
        shapes = {
            "motor": {
                "type": "sphere",
                "radius": 0.3,
                "center": [1.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "rotated": {
                "type": "rotate",
                "shape": "motor",
                "axis": "z",
                "angle": "$theta",
            },
        }
        prog = _prog(shapes, output="rotated", params={"theta": theta})

        for _ in range(2):
            if theta.grad is not None:
                theta.grad = None
            report = prog.mass_properties(mesher="sparse-dmc", resolution=64)
            loss = report.total_cg[0, 1]  # cg_y = sin(theta) * 1.0 (radius offset)
            loss.backward()
            assert theta.grad is not None
            assert torch.isfinite(theta.grad).all()
            # d(sin(theta_rad))/d(theta_deg) = cos(theta_rad) * pi/180
            theta_rad = math.radians(theta.item())
            expected = math.cos(theta_rad) * math.pi / 180.0
            assert theta.grad.item() == pytest.approx(expected, rel=0.05)


# ─── TestOptimizerLoop ────────────────────────────────────────────────────────


class TestOptimizerLoop:
    def test_sgd_converges_with_minimal_remeshing(self, monkeypatch):
        calls = _counted_get_mesh(monkeypatch)

        dx = torch.zeros(1, 3, requires_grad=True)
        shapes = {
            "body": {
                "type": "sphere",
                "radius": 0.3,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "moved": {"type": "translate", "shape": "body", "offset": "$dx"},
            # Fully-specified override (cg + inertia given): needs zero
            # meshing, at a fixed location. Small relative to the density
            # body so the target CG is reachable within the pose range.
            "counterweight": {
                "type": "sphere",
                "radius": 0.1,
                "center": [0.0, 0.0, 0.0],
                "mass_properties": {
                    "mass": 5.0,
                    "cg": [-1.0, 0.0, 0.0],
                    "inertia": [0.01, 0.01, 0.01],
                },
            },
        }
        prog = _prog(shapes, output=["moved", "counterweight"], params={"dx": dx})

        target = 0.6
        optimizer = torch.optim.SGD([dx], lr=0.5)
        losses = []
        for _ in range(4):
            optimizer.zero_grad()
            report = prog.mass_properties(mesher="sparse-dmc", resolution=32)
            cg_x = report.total_cg[0, 0]
            loss = (cg_x - target) ** 2
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0], "loss should decrease over the SGD loop"
        assert losses[-1] < 0.05, f"expected convergence, got final loss {losses[-1]}"

        # Density part ('body'): local moments don't depend on dx (pose
        # rides the datum's affine, not the mesh) -- built at most once
        # across all 4 steps. Override part ('counterweight'): zero meshes,
        # cg+inertia are both fully specified.
        assert calls["n"] <= 1, f"expected <=1 mesh build, got {calls['n']}"


# ─── TestFloat64PoseParam ─────────────────────────────────────────────────────


class TestFloat64PoseParam:
    def test_float64_pose_param_consistent_dtype_no_crash(self):
        dx = torch.zeros(1, 3, dtype=torch.float64)
        dx[0, 0] = 1.5
        shapes = {
            "motor": {
                "type": "sphere",
                "radius": 0.3,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "moved": {"type": "translate", "shape": "motor", "offset": "$dx"},
        }
        prog = _prog(shapes, output="moved", params={"dx": dx})
        report = prog.mass_properties(mesher="sparse-dmc", resolution=32)

        assert report.total_cg.dtype == torch.float64
        assert report.total_mass.dtype == torch.float64
        assert report.total_inertia_cg.dtype == torch.float64
        assert torch.isfinite(report.total_cg).all()
        assert report.total_cg[0, 0].item() == pytest.approx(1.5, abs=5e-2)
