# Neural Shape Implementation Plan for TorchCAD

---

## For Implementing Agent

**Read these files first (in order):**
1. `/Users/taebersold/Code/TorchCAD/CLAUDE.md` - Project coding standards
2. `/Users/taebersold/Code/TorchCAD/torchcad/core.py` - Shape class (add `is_neural`)
3. `/Users/taebersold/Code/TorchCAD/torchcad/stdlib/primitives.py` - Existing primitive patterns
4. `/Users/taebersold/Code/TorchCAD/torchcad/program.py` - Dispatch in `_build_single_shape()`
5. `/Users/taebersold/Code/TorchCAD/torchcad/stdlib/operations.py` - Where to add CSG warning

**Implementation order:**
1. Add `is_neural` attribute to Shape class in `core.py`
2. Create new file `torchcad/stdlib/neural.py` with `neural3d()` and `neural2d()`
3. Add dispatch in `program.py` for `type: neural3d` and `type: neural2d`
4. Add CSG warning in `operations.py` (union, intersection, difference)
5. Export from `stdlib/__init__.py`
6. Create mock example in `examples/core/neural_shape/`
7. Write tests in `tests/test_neural.py`
8. Update documentation (README.md, shapes_guide.md, new neural_shapes.md)

**Key requirements:**
- Tensor shapes: `[B, N, 3] → [B, N]` for 3D, `[B, N, 2] → [B, N]` for 2D
- Freeze model weights on load (no accidental training)
- Gradients MUST flow through for backprop (no `torch.no_grad()`)
- Probe test must verify gradient flow, not just forward pass
- CSG warning fires once per session

**Reference implementation at:**
`/Users/taebersold/Code/Python Playground/Simple Sphere SDF/inference.py`
(Note: needs adaptation - see "Changes Needed" in this plan for what differs from TorchCAD interface)

---

## Summary

Add `neural3d` and `neural2d` shape types that wrap neural network SDFs as TorchCAD primitives. This enables mixing learned geometry with analytical SDFs and CSG operations.

- **neural3d**: 3D neural SDF, input `[B, N, 3]` → output `[B, N]`
- **neural2d**: 2D neural SDF with plane, input `[B, N, 2]` → output `[B, N]`

---

## Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Interface pattern | Function returning Shape | Matches existing primitives (sphere, box, etc.) |
| NN calling convention | `[B, N, 3] -> [B, N]` | Batched inference from the start |
| Path resolution | Relative to YAML | Most portable, self-contained projects |
| Conditioning | Dict passed to forward() | Flexible for latent codes, time, etc. |
| CSG behavior | Raw mode + warning | Fast default, user responsible for NN quality |
| Metadata | Required from load_model() | Self-documenting, enables validation |
| Memory handling | Chunked evaluation (default 64K points) | Prevents OOM on large meshes (512³ = 134M points) |
| Weight safety | Freeze on load | Prevent accidental training, allow input gradients |
| Output type | SDF only | Occupancy → user converts in inference.py |
| Validation | Basic (metadata + 100pt probe) | Catch obvious errors without slowing load |
| File organization | New `neural.py` | Separate file - neural code is substantial |

---

## Files to Modify

| File | Change |
|------|--------|
| `torchcad/core.py` | Add `is_neural` attribute to Shape class |
| `torchcad/stdlib/neural.py` | **New file** - `neural()` function + helpers |
| `torchcad/stdlib/__init__.py` | Export `neural` from neural.py |
| `torchcad/program.py` | Add dispatch for `type: neural` |
| `torchcad/stdlib/operations.py` | Add CSG warning for neural shapes |
| `torchcad/loader.py` | Pass YAML path for relative resolution |
| `tests/test_neural.py` | New test file |
| `examples/core/neural_shape/` | Example neural shape package |

---

## Implementation Steps

### 1. Update Shape class (`torchcad/core.py`)

Add `is_neural` attribute to track neural shapes for CSG warning:

```python
class Shape:
    def __init__(
        self,
        sdf_fn: Callable[[Tensor], Tensor],
        batch_size: Optional[int] = None,
        plane: Optional[str] = None,
        is_neural: bool = False,  # NEW
    ):
        self.sdf_fn = sdf_fn
        self.batch_size = batch_size
        self.plane = plane
        self.is_neural = is_neural  # NEW
```

### 2. Define inference.py interface contract

User provides a directory with:
```
models/my_shape/
├── inference.py      # Required: load_model() and forward()
├── weights.pt        # Or other weight files
└── README.md         # Optional documentation
```

**Required interface in inference.py:**

```python
from typing import Tuple
import torch
from torch import Tensor
import torch.nn as nn

### METADATA for neural3d

```python
METADATA = {
    # Required fields
    "name": str,           # Human-readable name
    "version": str,        # Semantic version
    "dim": 3,              # 3D shape

    # Shape specification
    "bounds": {            # Suggested meshing bounds
        "x": [float, float],
        "y": [float, float],
        "z": [float, float],
    },
    "input": {
        "points": {
            "shape": "[B, N, 3]",
            "range": [float, float],  # Expected coordinate range
        },
    },
    "output": {
        "sdf": {"shape": "[B, N]"},
    },

    # Conditioning (optional)
    "conditioning": {
        "param_name": {
            "dim": int,
            "required": bool,
            "description": str,
        },
    },

    # Performance hints (optional)
    "chunk_size": int,  # Optimal batch size for inference (default: 65536)
}
```

### METADATA for neural2d

```python
METADATA = {
    "name": str,
    "version": str,
    "dim": 2,  # 2D shape
    "bounds": {  # 2D bounds only
        "u": [float, float],  # First axis of plane
        "v": [float, float],  # Second axis of plane
    },
    "input": {
        "points": {
            "shape": "[B, N, 2]",  # 2D coordinates
            "range": [float, float],
        },
    },
    "output": {
        "sdf": {"shape": "[B, N]"},
    },
    "conditioning": {...},
    "chunk_size": int,
}
```


def load_model(device: str) -> Tuple[nn.Module, dict]:
    """
    Load model and return metadata.

    Args:
        device: "cpu", "cuda", or "mps"

    Returns:
        model: The loaded neural network
        metadata: Dict matching METADATA schema above
    """
    weights_path = Path(__file__).parent / "weights.pt"
    model = ...
    return model, METADATA


def forward(
    model: nn.Module,
    points: Tensor,       # [B, N, 3]
    conditioning: dict,   # {"latent": [B, D], "time": [B, 1], ...}
) -> Tensor:              # [B, N]
    """
    Evaluate SDF at batched points with conditioning.

    Args:
        model: The loaded model from load_model()
        points: Query points, shape [B, N, 3]
        conditioning: Dict of conditioning tensors, all with batch dim B

    Returns:
        SDF values, shape [B, N]. Negative = inside, positive = outside.
    """
    ...
```

### 3. Add neural() function (`torchcad/stdlib/primitives.py`)

```python
import importlib.util
import warnings
from pathlib import Path

def neural(
    path: str,
    yaml_dir: str = None,  # Directory of YAML file for relative resolution
    device: str = "cpu",
    **conditioning,
) -> Shape:
    """
    Create a shape from a neural SDF network.

    Args:
        path: Path to neural shape directory (relative to YAML or absolute)
        yaml_dir: Directory containing the YAML file (for relative paths)
        device: Device for inference ("cpu", "cuda", "mps")
        **conditioning: Conditioning parameters (latent codes, time, etc.)

    Returns:
        Shape with neural SDF evaluation

    Example YAML:
        shapes:
          learned_part:
            type: neural
            path: ./models/bunny/
            latent: $my_latent
    """
    # Resolve path relative to YAML
    shape_path = Path(path)
    if not shape_path.is_absolute() and yaml_dir:
        shape_path = Path(yaml_dir) / shape_path
    shape_path = shape_path.resolve()

    # Load inference module
    inference_path = shape_path / "inference.py"
    if not inference_path.exists():
        raise FileNotFoundError(
            f"Neural shape requires inference.py at {inference_path}"
        )

    spec = importlib.util.spec_from_file_location("inference", inference_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Load model and metadata
    model, metadata = module.load_model(device)

    # FREEZE weights - prevent accidental training, allow input gradients
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    # Validate metadata
    _validate_metadata(metadata, shape_path)

    # Validate conditioning
    _validate_conditioning(conditioning, metadata, shape_path)

    # Probe model with test input
    _probe_neural_shape(module, model, metadata, device)

    # Determine batch size from conditioning
    batch_size = _get_neural_batch_size(conditioning, metadata)

    # Get chunk size from metadata (default 65536 for ~reasonable GPU memory)
    chunk_size = metadata.get("chunk_size", 65536)

    # Create SDF function with chunked evaluation
    def sdf_fn(p: Tensor) -> Tensor:
        """[N, 3] -> [B, N] with chunked evaluation for memory efficiency."""
        N = p.shape[0]
        B = batch_size

        # Move conditioning to device once
        cond_device = {
            k: v.to(device) if isinstance(v, Tensor) else v
            for k, v in conditioning.items()
        }

        # Chunked evaluation for large point sets
        if N <= chunk_size:
            # Small enough to evaluate at once
            p_batched = p.unsqueeze(0).expand(B, -1, -1).to(device)
            sdf = module.forward(model, p_batched, cond_device)
        else:
            # Chunk evaluation to avoid OOM
            results = []
            for i in range(0, N, chunk_size):
                chunk = p[i:i+chunk_size]  # [chunk_size, 3]
                chunk_batched = chunk.unsqueeze(0).expand(B, -1, -1).to(device)
                chunk_sdf = module.forward(model, chunk_batched, cond_device)
                results.append(chunk_sdf)
            sdf = torch.cat(results, dim=1)  # [B, N]

        # Validate output shape
        assert sdf.shape == (B, N), (
            f"Neural SDF returned shape {sdf.shape}, expected [{B}, {N}]"
        )

        return sdf

    return Shape(sdf_fn, batch_size=batch_size, is_neural=True)


def neural2d(
    path: str,
    plane: str,  # Required: 'xy', 'xz', or 'yz'
    yaml_dir: str = None,
    device: str = "cpu",
    **conditioning,
) -> Shape:
    """
    Create a 2D shape from a neural SDF network.

    Args:
        path: Path to neural shape directory
        plane: Which plane the 2D shape lies in ('xy', 'xz', 'yz')
        yaml_dir: Directory containing the YAML file
        device: Device for inference
        **conditioning: Conditioning parameters

    Returns:
        Shape with neural 2D SDF evaluation

    Example YAML:
        shapes:
          learned_profile:
            type: neural2d
            path: ./models/profile/
            plane: xy
    """
    if plane not in ('xy', 'xz', 'yz'):
        raise ValueError(f"plane must be 'xy', 'xz', or 'yz', got '{plane}'")

    # ... similar loading/validation as neural3d ...

    # Map plane to coordinate indices
    plane_indices = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}
    idx0, idx1 = plane_indices[plane]

    def sdf_fn(p: Tensor) -> Tensor:
        """[N, 3] -> [B, N] - extracts 2D coords from 3D points."""
        N = p.shape[0]
        B = batch_size

        # Extract 2D coordinates based on plane
        p_2d = torch.stack([p[:, idx0], p[:, idx1]], dim=-1)  # [N, 2]

        # Expand for batched inference: [N, 2] -> [B, N, 2]
        p_batched = p_2d.unsqueeze(0).expand(B, -1, -1).to(device)

        # ... chunked evaluation similar to 3D ...
        sdf = module.forward(model, p_batched, cond_device)  # [B, N]

        return sdf

    return Shape(sdf_fn, batch_size=batch_size, plane=plane, is_neural=True)


def _validate_metadata(metadata: dict, path: Path) -> None:
    """Check required metadata fields."""
    required = ["name", "version", "bounds", "input", "output"]
    missing = [f for f in required if f not in metadata]
    if missing:
        raise ValueError(
            f"Neural shape at {path} missing required metadata: {missing}"
        )


def _validate_conditioning(cond: dict, metadata: dict, path: Path) -> None:
    """Check conditioning matches metadata spec."""
    spec = metadata.get("conditioning", {})

    for name, info in spec.items():
        if info.get("required", False) and name not in cond:
            raise ValueError(
                f"Neural shape at {path} requires conditioning '{name}'"
            )

        if name in cond:
            tensor = cond[name]
            expected_dim = info["dim"]
            if tensor.shape[-1] != expected_dim:
                raise ValueError(
                    f"Conditioning '{name}' has dim {tensor.shape[-1]}, "
                    f"expected {expected_dim}"
                )


def _probe_neural_shape(module, model, metadata, device: str) -> None:
    """Test neural shape with dummy input and verify gradient flow."""
    import torch

    bounds = metadata["bounds"]

    # Create test points within bounds (with requires_grad for gradient check)
    test_points = torch.rand(1, 100, 3, device=device, requires_grad=True)
    for i, axis in enumerate(["x", "y", "z"]):
        lo, hi = bounds[axis]
        test_points.data[:, :, i] = test_points.data[:, :, i] * (hi - lo) + lo

    # Build conditioning for probe
    test_cond = {}
    for name, info in metadata.get("conditioning", {}).items():
        if info.get("required", False):
            dim = info["dim"]
            test_cond[name] = torch.zeros(1, dim, device=device, requires_grad=True)

    # Test 1: Forward pass works and returns correct shape
    try:
        output = module.forward(model, test_points, test_cond)
        assert output.shape == (1, 100), f"Unexpected shape: {output.shape}"
    except Exception as e:
        raise RuntimeError(
            f"Neural shape forward() failed: {e}"
        )

    # Test 2: Gradients flow through (catches torch.no_grad() inside forward)
    try:
        output.sum().backward()

        if test_points.grad is None:
            raise RuntimeError(
                "Gradients do not flow to input points. "
                "Remove any torch.no_grad() blocks in your forward() function."
            )

        if torch.all(test_points.grad == 0):
            raise RuntimeError(
                "Input gradients are all zero. "
                "Ensure forward() computes a function of the input points."
            )

    except RuntimeError as e:
        if "does not require grad" in str(e).lower():
            raise RuntimeError(
                "forward() blocks gradient computation. "
                "Remove torch.no_grad() from your forward() function. "
                "TorchCAD needs gradients for optimization and surface normals."
            )
        raise


def _get_neural_batch_size(conditioning: dict, metadata: dict) -> int:
    """Determine batch size from conditioning tensors."""
    batch_sizes = []
    for name, tensor in conditioning.items():
        if isinstance(tensor, Tensor) and tensor.ndim >= 1:
            batch_sizes.append(tensor.shape[0])

    if not batch_sizes:
        return 1

    if len(set(batch_sizes)) > 1:
        raise ValueError(
            f"Conditioning tensors have mismatched batch sizes: {batch_sizes}"
        )

    return batch_sizes[0]
```

### 4. Add dispatch in program.py

In `_build_single_shape()`, add after other primitives (~line 246):

```python
elif shape_type == "neural3d":
    shape_def["yaml_dir"] = str(self.yaml_path.parent) if self.yaml_path else None
    shape_def["device"] = self.device
    from .stdlib import neural as neural_module
    return neural_module.neural3d(**shape_def)

elif shape_type == "neural2d":
    shape_def["yaml_dir"] = str(self.yaml_path.parent) if self.yaml_path else None
    shape_def["device"] = self.device
    from .stdlib import neural as neural_module
    return neural_module.neural2d(**shape_def)
```

Also need to track YAML path in CADProgram:
- Add `self.yaml_path` in `__init__` and `load()`

### 5. Add CSG warning in operations.py

Add helper function and warning:

```python
import warnings

# Module-level flag for once-per-session warning
_neural_csg_warned = False


def _check_neural_csg_warning(shapes: list, operation: str) -> None:
    """Warn once per session if neural shapes used in CSG."""
    global _neural_csg_warned

    if _neural_csg_warned:
        return

    has_neural = any(getattr(s, "is_neural", False) for s in shapes)
    if has_neural:
        warnings.warn(
            f"Neural SDF used in {operation}() operation. For correct CSG behavior, "
            "ensure the neural network was trained with Eikonal loss (|grad(f)|=1). "
            "Artifacts may occur with approximate SDFs. "
            "See documentation for details.",
            UserWarning,
            stacklevel=3,
        )
        _neural_csg_warned = True
```

Call this at the start of `union()`, `intersection()`, `difference()`:

```python
def union(*shapes: Shape) -> Shape:
    _check_neural_csg_warning(shapes, "union")
    # ... existing code
```

### 6. Update loader.py for YAML path tracking

Ensure YAML file path is available in CADProgram for relative resolution.

### 7. Export in __init__.py

```python
from .primitives import neural
```

### 8. Add to supported types list

In `program.py` error message, add "neural" to supported types list.

---

## Testing

### Unit Tests (`tests/test_neural.py`)

```python
# === Loading & Validation ===

def test_neural_shape_loads():
    """Test loading a neural shape from directory."""
    prog = CADProgram.load("examples/core/neural_shape/test.yaml")
    assert prog is not None

def test_neural_missing_inference_py():
    """Test error when inference.py is missing."""
    # Create temp dir without inference.py
    with pytest.raises(FileNotFoundError, match="requires inference.py"):
        primitives.neural(path="/tmp/empty_dir/")

def test_neural_missing_metadata():
    """Test error when metadata missing required fields."""
    # Mock inference.py that returns incomplete metadata
    with pytest.raises(ValueError, match="missing required metadata"):
        # ...

def test_neural_probe_wrong_shape():
    """Test error when probe test fails (wrong output shape)."""
    with pytest.raises(RuntimeError, match="Unexpected shape"):
        # ...

def test_neural_probe_no_grad_blocked():
    """Test error when forward() uses torch.no_grad()."""
    # Mock inference.py with torch.no_grad() in forward
    with pytest.raises(RuntimeError, match="blocks gradient"):
        # ...

# === SDF Evaluation ===

def test_neural_shape_sdf_output():
    """Test SDF evaluation returns correct shape [B, N]."""
    prog = CADProgram.load("examples/core/neural_shape/test.yaml")
    points = torch.rand(100, 3) * 2 - 1
    sdf = prog(points)
    assert sdf.shape == (1, 100)  # [B=1, N=100]

def test_neural_batched_conditioning():
    """Test batched latent codes produce [B, N] output."""
    # B=10 different latent codes
    latents = torch.randn(10, 256)
    prog = CADProgram.load("examples/core/neural_shape/conditioned.yaml")
    prog = prog.with_params(latent=latents)  # If supported
    points = torch.rand(100, 3)
    sdf = prog(points)
    assert sdf.shape == (10, 100)  # [B=10, N=100]

def test_neural_chunked_evaluation():
    """Test chunked evaluation for large point sets."""
    prog = CADProgram.load("examples/core/neural_shape/test.yaml")
    # More points than chunk_size (65536)
    points = torch.rand(100000, 3) * 2 - 1
    sdf = prog(points)
    assert sdf.shape == (1, 100000)

# === Gradient Flow ===

def test_neural_weights_frozen():
    """Test that model weights don't have requires_grad."""
    prog = CADProgram.load("examples/core/neural_shape/test.yaml")
    # Access internal model somehow and check
    # all(not p.requires_grad for p in model.parameters())

def test_neural_input_gradients():
    """Test gradients flow to input points."""
    prog = CADProgram.load("examples/core/neural_shape/test.yaml")
    points = torch.rand(100, 3, requires_grad=True)
    sdf = prog(points)
    sdf.sum().backward()
    assert points.grad is not None
    assert not torch.all(points.grad == 0)

def test_neural_conditioning_gradients():
    """Test gradients flow to conditioning tensors."""
    latent = torch.randn(1, 256, requires_grad=True)
    # ... build program with latent
    sdf = prog(points)
    sdf.sum().backward()
    assert latent.grad is not None

# === CSG Integration ===

def test_neural_csg_warning():
    """Test CSG warning is raised once for neural + analytical."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        prog = CADProgram.load("examples/core/neural_shape/csg_mix.yaml")
        points = torch.rand(10, 3)
        prog(points)
        assert len(w) == 1
        assert "Eikonal" in str(w[0].message)

def test_neural_csg_warning_once_only():
    """Test warning only fires once per session."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        # First union
        prog1 = CADProgram.load("examples/core/neural_shape/csg_mix.yaml")
        prog1(torch.rand(10, 3))
        # Second union - no new warning
        prog2 = CADProgram.load("examples/core/neural_shape/csg_mix2.yaml")
        prog2(torch.rand(10, 3))
        assert len(w) == 1  # Still just one warning

def test_neural_union_with_sphere():
    """Test union of neural shape with analytical sphere."""
    prog = CADProgram.load("examples/core/neural_shape/union_with_sphere.yaml")
    points = torch.rand(100, 3) * 4 - 2
    sdf = prog(points)
    assert sdf.shape == (1, 100)
    # Values should be reasonable (not NaN, not extreme)
    assert not torch.isnan(sdf).any()
    assert sdf.abs().max() < 100

# === Transforms ===

def test_neural_translate():
    """Test translated neural shape evaluates correctly."""
    prog = CADProgram.load("examples/core/neural_shape/translated.yaml")
    # Query at translated position
    points = torch.tensor([[5.0, 0.0, 0.0]])  # offset by [5,0,0]
    sdf = prog(points)
    # Should be similar to querying origin on untranslated shape

def test_neural_rotate():
    """Test rotated neural shape evaluates correctly."""
    prog = CADProgram.load("examples/core/neural_shape/rotated.yaml")
    points = torch.rand(100, 3) * 2 - 1
    sdf = prog(points)
    assert not torch.isnan(sdf).any()

# === Edge Cases ===

def test_neural_empty_conditioning():
    """Test neural shape with no conditioning required."""
    prog = CADProgram.load("examples/core/neural_shape/no_conditioning.yaml")
    sdf = prog(torch.rand(10, 3))
    assert sdf.shape == (1, 10)

def test_neural_conditioning_wrong_dim():
    """Test error when conditioning has wrong dimension."""
    with pytest.raises(ValueError, match="dim.*expected"):
        # Provide latent with wrong size
        pass

def test_neural_conditioning_missing_required():
    """Test error when required conditioning is missing."""
    with pytest.raises(ValueError, match="requires conditioning"):
        pass
```

### Mock Neural Shape for Testing

Create `examples/core/neural_shape/` with a simple mock:

```python
# examples/core/neural_shape/inference.py
import torch
from torch import Tensor
import torch.nn as nn

METADATA = {
    "name": "Test Sphere NN",
    "version": "1.0.0",
    "bounds": {"x": [-1, 1], "y": [-1, 1], "z": [-1, 1]},
    "input": {"points": {"shape": "[B, N, 3]", "range": [-1, 1]}},
    "output": {"sdf": {"shape": "[B, N]"}},
    "conditioning": {},
}


class MockSphereNet(nn.Module):
    """Fake NN that just computes sphere SDF."""

    def forward(self, points):
        return torch.norm(points, dim=-1) - 0.5


def load_model(device: str):
    model = MockSphereNet().to(device)
    return model, METADATA


def forward(model, points, conditioning):
    return model(points)
```

---

## YAML Syntax

### neural3d - 3D Neural SDF

```yaml
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-2.0, 2.0]
  resolution: 512
  batch_size: 1

params:
  my_latent: [0.1, 0.2, ...]  # 256 values for latent code

shapes:
  # 3D Neural shape
  learned_part:
    type: neural3d
    path: ./models/bunny/    # relative to this YAML file
    latent: $my_latent       # conditioning from params

  # Mix with analytical
  combined:
    type: union
    shapes: [learned_part, some_sphere]

output: learned_part
```

### neural2d - 2D Neural SDF

```yaml
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-1.0, 1.0]
  resolution: 512
  batch_size: 1

shapes:
  # 2D Neural profile (in XY plane)
  learned_profile:
    type: neural2d
    path: ./models/gear_profile/
    plane: xy                  # Required: xy, xz, or yz

  # Extrude to 3D
  extruded:
    type: extrude
    shape: learned_profile
    axis: z
    bounds: [-0.5, 0.5]

output: extruded
```

### neural2d with revolve

```yaml
shapes:
  # 2D profile in XY plane
  vase_profile:
    type: neural2d
    path: ./models/vase_profile/
    plane: xy

  # Revolve around Y axis to make 3D vase
  vase:
    type: revolve
    shape: vase_profile
    axis: y
    start_angle: 0
    end_angle: 360

output: vase
```

---

## Documentation Plan

### 1. Update `README.md`

Add to "Available Primitives & Operations" table:

```markdown
### Neural Primitives
| Primitive | Parameters |
|-----------|------------|
| `neural` | `path`, `**conditioning` |
```

Add new section after "Formula Primitives":

```markdown
### Neural SDF Shapes

Wrap neural network SDFs as TorchCAD primitives:

\`\`\`yaml
shapes:
  learned_bunny:
    type: neural
    path: ./models/bunny/    # relative to YAML file
    latent: $my_latent       # conditioning (optional)
\`\`\`

**Requirements:**
- Directory must contain `inference.py` with `load_model()` and `forward()` functions
- See [Neural Shape Guide](documentation/neural_shapes.md) for interface details

**Warning:** Neural SDFs may produce artifacts in CSG operations if not trained with
Eikonal loss. See documentation for best practices.

**Future:** Symmetric neural primitives (`neural3d_symmetric`) - NN learns half,
other half mirrored. See [neural_shape_plan.md](documentation/neural_shape_plan.md).
\`\`\`

### 2. Update `examples/core/shapes_guide.md`

Add new section "Neural Shapes":

```markdown
## Neural Shapes

Neural shapes wrap trained neural network SDFs as TorchCAD primitives.

### Basic Usage

\`\`\`yaml
shapes:
  learned_part:
    type: neural3d
    path: ./models/my_model/
\`\`\`

### With Conditioning (Latent Codes)

\`\`\`yaml
params:
  shape_latent: [0.1, 0.2, ..., 0.256]  # 256-dim latent

shapes:
  learned_part:
    type: neural3d
    path: ./models/deepsdf_bunny/
    latent: $shape_latent
\`\`\`

### Creating a Neural Shape Package

Your model directory must contain `inference.py`:

\`\`\`
models/my_model/
├── inference.py    # Required: load_model() and forward()
├── weights.pt      # Your trained weights
└── README.md       # Optional documentation
\`\`\`

### Mixing with Analytical Shapes

Neural shapes can be combined with CSG operations:

\`\`\`yaml
shapes:
  neural_base:
    type: neural3d
    path: ./models/base/

  hole:
    type: sphere
    radius: 0.3
    center: [0.5, 0, 0]

  result:
    type: difference
    shapes: [neural_base, hole]
\`\`\`

**Warning:** CSG with neural shapes may produce artifacts if the network
wasn't trained with Eikonal loss (|∇f|=1).

### Transforms

Neural shapes support all transforms (translate, rotate, mirror):

\`\`\`yaml
shapes:
  base:
    type: neural3d
    path: ./models/bunny/

  moved:
    type: translate
    shape: base
    offset: [2, 0, 0]
\`\`\`

### Future: Symmetric Neural Shapes

Not yet implemented, but planned: `neural3d_symmetric` where the NN only learns
half the shape and the other half is automatically mirrored. This reduces training
data requirements and guarantees exact symmetry.
```

### 3. New file: `documentation/neural_shapes.md`

Comprehensive guide covering:

1. **Overview** - What neural shapes are and when to use them
2. **Quick Start** - Minimal example to get started
3. **Interface Contract** - Full `inference.py` specification with METADATA schema
4. **Conditioning** - How to use latent codes and other parameters
5. **Batched Evaluation** - Using B different latents in parallel
6. **Performance** - Chunk size tuning, GPU usage
7. **CSG Compatibility** - Eikonal loss, expected SDF properties
8. **Gradient Flow** - How to use neural shapes in optimization
9. **Troubleshooting** - Common errors and solutions
10. **Examples** - Full worked examples

### 4. Example files to create

```
examples/core/neural_shape/
├── test.yaml                    # Basic neural shape
├── conditioned.yaml             # With latent code
├── csg_mix.yaml                 # Union with sphere
├── translated.yaml              # With translate transform
├── inference.py                 # Mock NN for testing
└── README.md                    # Example documentation
```

---

## Verification

1. **Load test**: `python -c "from torchcad import CADProgram; p = CADProgram.load('examples/core/neural_shape/test.yaml'); print(p)"`

2. **SDF test**: Evaluate SDF at points, verify output shape is `[B, N]`

3. **Mesh test**: Extract mesh from neural shape, visualize

4. **CSG test**: Union neural with sphere, verify warning appears once

5. **Gradient test**: Verify backprop works for input points

6. **Run all tests**: `python tests/test_neural.py`

7. **Documentation check**: Review all updated docs render correctly

---

## Potential Downsides & Shortcomings

### 1. CSG Quality Issues (Known Limitation)

**Problem:** Neural SDFs are often approximate - they don't satisfy `|∇f| = 1`. This causes:
- Visible seams/discontinuities at boolean boundaries
- `smooth_union` with `k` parameter behaves unpredictably
- Distance values may be scaled incorrectly far from surface

**Current mitigation:** Warning only. User is responsible for NN quality.

**What we're NOT doing:** Gradient normalization (`f / |∇f|`), which would fix this but is 3-5x slower.

### 2. Performance Gap

**Problem:** Neural SDFs are ~1000-10000x slower than analytical primitives.
- Sphere: ~5 FLOPs per point
- Small MLP: ~50K FLOPs per point

**Impact:**
- Meshing at 512³ takes seconds with analytical, minutes with neural
- Mixed CSG (neural + analytical) is bottlenecked by the neural part

**Current mitigation:** Chunked evaluation prevents OOM but doesn't speed things up.

### 3. Device Management Complexity

**Problem:** Points might be on CPU, NN might want GPU, conditioning might be somewhere else.

**Current plan:** Neural shape has a `device` parameter, moves everything there.

**Potential issues:**
- Extra memory copies if points come from CPU meshing
- MPS fallback complexity (torch.unique issues)
- No automatic device detection

### 4. Module Loading is Fragile

**Problem:** Using `importlib` to load arbitrary Python files:
- No sandboxing - loaded code can do anything
- Module caching issues if user modifies inference.py
- Relative imports inside inference.py may break

**Current mitigation:** None. Trust the user.

### 5. Batch Size Interaction is Complex

**Problem:** TorchCAD's B (shape variants) vs. NN's typical usage:
- User wants 10 latent codes → B=10
- Each evaluation expands points to [10, N, 3]
- Memory usage: 10x

**Edge case:** What if conditioning has B=10 but user calls `with_params()` to create B=5 variants? Currently undefined.

### 6. Gradient Flow Through Neural Shapes

**Requirement:** Gradients MUST flow through neural shapes for:
- Computing ∂output/∂input (e.g., surface normals, optimization)
- Backprop through conditioning/latent codes

**Solution:** Freeze model weights on load, but keep computation graph intact:
```python
model.eval()
for param in model.parameters():
    param.requires_grad_(False)  # Freeze weights
# But DON'T use torch.no_grad() - allow input gradients
```

This ensures:
- No accidental weight modification (safe inference-only mode)
- Gradients flow to inputs (points, conditioning) via autograd
- Compatible with TorchCAD's differentiable meshing

### 7. Probe Test Coverage

**What probe catches:**
- Wrong output shape
- Forward function signature errors
- Missing gradient flow (torch.no_grad() detection)

**What probe may miss:**
- Edge cases (corners, thin features)
- Non-representative zero conditioning
- Chunked evaluation path issues

### 8. Metadata Schema Not Formally Validated

**Problem:** We check for required keys but not types/structure:
- `bounds["x"]` could be wrong format
- `conditioning` entries could have wrong fields
- No JSON Schema or similar formal validation

---

## Resolved Design Questions

### Q1: Transforms on neural shapes
**Decision:** Works correctly. Transforms apply inverse transform to query points before passing to NN. If shape is outside meshing bounds, it simply won't be meshed. No special handling needed.

### Q2: `with_params()` interaction
**Decision:** Defer for now. Document as future work. BUT: Batched conditioning (B different latent codes in parallel) is supported from the start.

### Q3: Multiple weight files
**Decision:** Leave to inference.py. The `load_model()` function handles all file loading internally. TorchCAD doesn't need to know about weight file structure.

### Q4: Occupancy networks
**Decision:** SDF-only. If user has occupancy network, they convert in their inference.py:
```python
def forward(model, points, conditioning):
    occupancy = model(points)  # [0, 1]
    return occupancy - 0.5  # pseudo-SDF
```

### Q5: Weight safety
**Decision:** Freeze all model weights on load. Gradients flow to inputs only. No accidental training.

### Q6: Validation level
**Decision:** Basic checks - required metadata fields + probe with 100 random points.

### Q7: File organization
**Decision:** Keep `neural()` in `primitives.py` alongside other shape functions.

---

## Future Extensions (Not in This PR)

- [ ] `with_params()` support for conditioning override
- [ ] Gradient normalization option (`normalize=True`)
- [ ] Automatic chunk size tuning based on GPU memory
- [ ] Hot-reload of models when weights change
- [ ] ONNX runtime support
- [ ] `describe_neural_shape()` CLI command
- [ ] Formal JSON Schema validation for metadata
- [ ] **Symmetric neural primitives** (`neural3d_symmetric`, `neural2d_symmetric`)
  - NN learns only half the shape, other half is mirrored
  - Specify symmetry plane(s): `symmetry: [x]` or `symmetry: [x, y]`
  - Reduces training data requirements and enforces exact symmetry
  - Example: `neural3d_symmetric` with `symmetry: [x]` mirrors across YZ plane
