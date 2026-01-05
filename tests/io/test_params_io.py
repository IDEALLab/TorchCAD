"""Tests for :mod:`torchcad.params_io` (param-batch save/load + YAML fingerprint)."""

import pytest
import torch

from torchcad import params_io

YAML_A = """\
name: test
params:
  width: 2.0
  height: 3.0
  depth: 1.0
bounds:
  x: [-2, 2]
  y: [-2, 2]
  z: [-2, 2]
  resolution: 32
  batch_size: 1
shapes:
  b: {type: box, size: [$width, $height, $depth], center: [0, 0, 0]}
output: b
"""


def _write(tmp_path, text, name="prog.yaml"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_fingerprint_ignores_comments(tmp_path):
    a = _write(tmp_path, YAML_A, "a.yaml")
    commented = YAML_A.replace("name: test", "name: test  # hello") + "\n# trailing\n"
    b = _write(tmp_path, commented, "b.yaml")
    assert params_io.yaml_fingerprint(a) == params_io.yaml_fingerprint(b)


def test_fingerprint_changes_on_value(tmp_path):
    a = _write(tmp_path, YAML_A, "a.yaml")
    b = _write(tmp_path, YAML_A.replace("width: 2.0", "width: 9.0"), "b.yaml")
    assert params_io.yaml_fingerprint(a) != params_io.yaml_fingerprint(b)


def test_fingerprint_changes_on_reorder(tmp_path):
    a = _write(tmp_path, YAML_A, "a.yaml")
    reordered = YAML_A.replace(
        "  width: 2.0\n  height: 3.0\n  depth: 1.0",
        "  height: 3.0\n  width: 2.0\n  depth: 1.0",
    )
    b = _write(tmp_path, reordered, "b.yaml")
    assert params_io.yaml_fingerprint(a) != params_io.yaml_fingerprint(b)


@pytest.mark.parametrize("suffix", [".safetensors", ".pt"])
def test_roundtrip_stamped(tmp_path, suffix):
    yaml_path = _write(tmp_path, YAML_A)
    names = ["width", "height", "depth"]
    tensor = torch.tensor([[2.0, 3.0, 1.0], [1.0, 1.0, 1.0]])
    out = tmp_path / f"designs{suffix}"
    params_io.save_param_batch(out, tensor, yaml_path=yaml_path, param_names=names)
    loaded, meta = params_io.load_param_batch(out)
    assert torch.allclose(loaded, tensor)
    assert meta is not None
    assert meta["yaml_fingerprint"] == params_io.yaml_fingerprint(yaml_path)
    assert meta["param_names"] == names
    assert meta["format"] == "torchcad-param-batch-v1"


def test_bare_tensor_pt_has_no_meta(tmp_path):
    out = tmp_path / "bare.pt"
    torch.save(torch.zeros(3, 4), out)
    loaded, meta = params_io.load_param_batch(out)
    assert meta is None
    assert tuple(loaded.shape) == (3, 4)


def test_save_validates_shape_and_names(tmp_path):
    yaml_path = _write(tmp_path, YAML_A)
    with pytest.raises(ValueError):
        params_io.save_param_batch(
            tmp_path / "x.pt", torch.zeros(5), yaml_path=yaml_path, param_names=["w"]
        )
    with pytest.raises(ValueError):
        params_io.save_param_batch(
            tmp_path / "x.pt",
            torch.zeros(2, 3),
            yaml_path=yaml_path,
            param_names=["w", "h"],
        )
