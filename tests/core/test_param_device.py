"""A program builds its constants on the device of its params, whatever torch's default device is."""

from pathlib import Path

import pytest
import torch

from torchcad.program import CADProgram

ROOT = Path(__file__).resolve().parents[2]
YAMLS = [
    path
    for folder in ("tests/programs", "examples")
    for path in sorted((ROOT / folder).rglob("*.yaml"))
]


def _tensor_params(prog: CADProgram, device: str) -> dict[str, torch.Tensor]:
    """Every numeric param of the program as a [B, K] float32 tensor on device."""
    out = {}
    for name, value in prog.params.items():
        if isinstance(value, bool) or not isinstance(value, (int, float, list)):
            continue
        try:
            row = torch.tensor(value, dtype=torch.float32).reshape(1, -1)
        except (TypeError, ValueError):
            continue
        out[name] = row.expand(prog.batch_size, -1).clone().to(device)
    return out


def _programs_with_params() -> list[Path]:
    """Test programs and examples that have numeric params to put on a device."""
    paths = []
    for path in YAMLS:
        try:
            prog = CADProgram.load_from_yaml(path)
        except Exception:
            continue
        if _tensor_params(prog, "cpu"):
            paths.append(path)
    return paths


NEURAL = "a neural model loads on device= or on the best device (cuda > mps > cpu), not the params'"
PATHS = _programs_with_params()
IDS = [str(path.relative_to(ROOT)) for path in PATHS]


def _fields(prog: CADProgram, points: torch.Tensor) -> list[torch.Tensor]:
    names: list[str | None] = [*prog.body_names] or [None]
    return [prog.get_shape(name)(points) for name in names]


@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_constants_follow_cpu_params_not_default_device(path: Path) -> None:
    """CPU params under default device "meta": every tensor the build makes lands on the CPU."""
    if "neural" in path.parts[-2]:
        pytest.skip(NEURAL)
    base = CADProgram.load_from_yaml(path)
    points = torch.rand(64, 3, generator=torch.Generator().manual_seed(0)) * 2 - 1
    params = _tensor_params(base, "cpu")
    with torch.device("meta"):
        fields = _fields(base.with_params(**params), points)
    assert all(field.device.type == "cpu" for field in fields)


def _other_device() -> str | None:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


@pytest.mark.skipif(_other_device() is None, reason="needs a CUDA or MPS device")
@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_params_on_device_build_and_evaluate(path: Path) -> None:
    """Params on CUDA/MPS, no default device: the program builds and evaluates there, as on the CPU."""
    if "neural" in path.parts[-2]:
        pytest.skip(NEURAL)
    device = _other_device()
    assert device is not None
    base = CADProgram.load_from_yaml(path)
    points = torch.rand(64, 3, generator=torch.Generator().manual_seed(0)) * 2 - 1
    on_device = base.with_params(**_tensor_params(base, device))
    assert on_device.device.type == device
    expected = _fields(base.with_params(**_tensor_params(base, "cpu")), points)
    fields = _fields(on_device, points.to(device))
    for field, reference in zip(fields, expected):
        assert field.device.type == device
        torch.testing.assert_close(field.cpu(), reference, rtol=1e-4, atol=1e-4)
    out = on_device(points.to(device))
    for field in out.values() if isinstance(out, dict) else [out]:
        assert field.device.type == device
