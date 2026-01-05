# Formula Implementation Plan: Custom Equations in YAML

**Status:** ✅ COMPLETED
**Created:** 2026-01-12
**Implemented:** 2026-01-13 (commit f57586d)
**Goal:** Add `formula3d` and `formula2d` primitives that accept string mathematical expressions in YAML

---

## ✅ Implementation Completed (2026-01-13)

**Commit:** `f57586da0dcf3a274af50a13ffed0be3115005cf`

### What Was Built

All planned features were successfully implemented:

1. **Expression Parser** (`torchcad/expression.py` - 343 lines)
   - 4-phase pipeline: Preprocessing → AST Validation → PyTorch Codegen → Integration
   - Security: AST-based parsing with whitelist validation (no `eval()`)
   - Supported operations: `+, -, *, /, sqrt()`, unary `-`
   - Parameter substitution: `$param_name` → validated and substituted
   - 2D plane constraint validation

2. **Formula Primitives** (`torchcad/stdlib/primitives.py`)
   - `formula3d(expression, **params)` - 3D custom shapes
   - `formula2d(expression, plane, **params)` - 2D custom shapes with plane validation
   - Full batching support with `[B, K]` parameter tensors
   - Closure pattern for fixed parameters at Shape creation time

3. **YAML Integration** (`torchcad/program.py`)
   - Dispatch added for `formula3d` and `formula2d` types
   - Exports added to `torchcad/stdlib/__init__.py`

4. **Example YAML Files**
   - `examples/core/yaml/formula_sphere.yaml` - Custom sphere using formula3d
   - `examples/core/yaml/formula_circle.yaml` - Custom circle using formula2d
   - `examples/core/yaml/formula_torus.yaml` - Torus with nested expressions
   - `examples/core/yaml/formula_naca_airfoil.yaml` - Complex airfoil profile with extrusion

5. **Comprehensive Tests** (`tests/test_formula.py` - 524 lines)
   - Core functionality: expression parsing, operator precedence, parameters
   - 2D formulas: plane validation, out-of-plane variable detection
   - Error cases: syntax errors, unknown params/functions, invalid planes
   - Batching: batched parameters, broadcasting, batch size validation
   - Integration: YAML loading, mesh extraction, boolean ops, transforms
   - Special cases: division by zero, negative sqrt, edge cases

6. **Documentation Updates**
   - `README.md` updated with formula primitives section
   - This plan document (implementation record)

### Implementation Matches Plan

The implementation follows the design plan exactly:
- ✅ 4-phase pipeline architecture as specified
- ✅ `ast.parse()` with whitelist validation (no security issues)
- ✅ Parameter preprocessing with `$param` → `__param`
- ✅ Recursive lambda building for PyTorch codegen
- ✅ Closure pattern for parameter handling
- ✅ Broadcasting: `[1, N]` op `[B, 1]` → `[B, N]`
- ✅ 2D plane constraint validation
- ✅ All success criteria met

### Additional Features Not in Original Plan

- **NACA airfoil example** - Demonstrates practical usage with complex formulas and extrusion
- **Division warning detection** - Parser detects division and adds warning to docstring
- **Empty expression validation** - Catches empty/whitespace-only expressions

### Test Coverage

All planned test categories implemented:
- ✅ Core functionality (expressions, operators, precedence)
- ✅ 2D formula handling (plane validation)
- ✅ Error cases with clear messages
- ✅ Batching support
- ✅ Integration with rest of TorchCAD
- ✅ Special cases and edge conditions

### Known Limitations (As Designed)

1. **Fixed parameters at Shape creation** - Parameters are closed over when Shape is created. To change parameters, use `CADProgram.with_params()` or create new Shape.
2. **Limited operator set** - Initial implementation supports 5 operators (`+, -, *, /, sqrt`). Future phases can add `abs`, `min`, `max`, trig functions.
3. **No expression optimization** - Expressions are evaluated as-is without optimization. Performance is adequate for current use cases.

---

## 1. Overview

Add support for custom mathematical expressions in YAML, allowing users to define shapes using arbitrary formulas instead of being limited to built-in primitives.

**Example usage:**
```yaml
shapes:
  custom_sphere:
    type: formula3d
    expression: "sqrt(x*x + y*y + z*z) - $radius"

  custom_circle:
    type: formula2d
    plane: xy
    expression: "sqrt(x*x + y*y) - $radius"  # z not allowed

params:
  radius: 1.0
```

---

## 2. Detailed Implementation Design (Finalized)

**Status:** Design phase completed - ready for implementation
**Last Updated:** 2026-01-13

### 2.1 Parameter Handling Approach

- **Preprocessing**: Replace `$param` → `__param` (double underscore prefix) for AST parsing
- **Tensor conversion**: Primitives handle `ensure_batched_tensor()` and `get_batch_size()`, not parser
- **Closure pattern**: Params closed over in primitive to match Shape interface
  - **Limitation**: Parameters are fixed at Shape creation time (documented in LIMITATIONS.md)
  - To change params: use `CADProgram.with_params()` or create new Shape
- **Broadcasting**: PyTorch automatic broadcasting: `[1, N] op [B, 1] → [B, N]`

### 2.2 Four-Phase Pipeline

The formula parser implements a four-phase pipeline:

| Phase | Input | Output | Responsibility |
|-------|-------|--------|----------------|
| **1. Preprocessing** | `"sqrt(x*x) - $radius"`, `params` dict | `"sqrt(x*x) - __radius"`, `param_map` | Replace `$` with `__`, validate params exist |
| **2. AST Validation** | Preprocessed expression | Validated AST, variables used | Parse with `ast.parse()`, validate whitelist, detect variables |
| **3. PyTorch Codegen** | AST, param_map | `sdf_fn(points, params)` | Recursive lambda building, detect division warnings |
| **4. Primitive Integration** | Expression, params, plane | `Shape` object | Call phases 1-3, wrap in Shape with batch_size |

**Phase 1 - Preprocessing:**
```python
def preprocess_params(expression: str, params: dict) -> tuple[str, dict]:
    """Replace $param with __param, validate params exist."""
    # Regex: r'\$([a-zA-Z_][a-zA-Z0-9_]*)'
    # Validates params exist in dict (eager validation)
    # Returns: ("sqrt(x*x) - __radius", {"__radius": "radius"})
```

**Phase 2 - AST Validation:**
```python
def validate_ast(node: ast.AST, param_map: dict, allowed_vars: list) -> None:
    """Recursively validate AST contains only safe operations."""
    # Whitelist: BinOp(Add/Sub/Mult/Div), UnaryOp(USub), Call(sqrt),
    #            Name(x/y/z/__params), Constant(numbers), Expression
    # Reject: Everything else (imports, attributes, etc.)


def detect_variables(tree: ast.AST) -> set[str]:
    """Walk AST and collect all variable names (x, y, z)."""
    # Separate pass with ast.walk() for simplicity
```

**Phase 3 - PyTorch Code Generation:**
```python
def ast_to_pytorch(tree: ast.AST, param_map: dict) -> Callable:
    """Convert validated AST to executable PyTorch function."""
    # Returns: sdf_fn(points: [N, 3], params: dict) -> [B, N]
    # Recursive lambda building (not string generation)
    # Coordinates: x = points[:, 0].unsqueeze(0) → [1, N]
    # Parameters: params["radius"] → [B, 1]
    # Broadcasting: [1, N] op [B, 1] → [B, N] (automatic)
    # Constants: Python scalars (PyTorch auto-converts)
    # Division warning: Detect ast.Div, add to docstring
```

**Phase 4 - Primitive Integration:**
```python
def formula3d(expression: str, **params) -> Shape:
    # 1. Convert params to [B, K] with ensure_batched_tensor()
    # 2. Determine batch_size with get_batch_size()
    # 3. Call parse_expression() → get sdf_fn(points, params_dict)
    # 4. Close over params: lambda p: sdf_fn(p, params_t)
    # 5. Return Shape(sdf_fn_closure, batch_size, plane=None)
```

### 2.3 Key Design Decisions

**Finalized choices from planning session:**

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **Param prefix (internal)** | `__` (double underscore) | Pythonic convention for internal names |
| **Param validation timing** | During preprocessing (eager) | Fail fast, simplest code |
| **Param name restrictions** | `[a-zA-Z0-9_]` only | Valid Python identifiers |
| **Who converts params to tensors** | Primitives (not parser) | Parser stays focused, matches sphere/box pattern |
| **Parser return format** | Just `sdf_fn` (tuple not needed) | Primitives determine batch_size themselves |
| **Params in closure or arg** | Argument to sdf_fn, then closed over | Flexible internally, matches Shape interface externally |
| **Constant handling** | Python scalars | PyTorch auto-converts, simpler than tensor creation |
| **Lambda closure** | Tested and verified | Works correctly with recursive function building |
| **Division warning** | Detect during codegen, add to docstring | User awareness without runtime overhead |
| **Power operator (`**`)** | Not in initial version | Add later if requested |
| **Floor div, modulo** | Not in initial version | Add later if requested |

### 2.4 Broadcasting Verification

PyTorch broadcasting tested and confirmed:
```python
# Coordinates: [1, N]
x = points[:, 0].unsqueeze(0)  # [1, 5]

# Parameters: [B, 1]
radius = torch.tensor([[1.0], [1.5], [2.0]])  # [3, 1]

# Operation: [1, N] - [B, 1] → [B, N]
result = x - radius  # [3, 5] ✓
```

Each row in output is a different batch item (different param value).
Each column is a query point.

---

## 3. Design Decisions (Original)

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **YAML syntax** | String expressions only | Keep it simple, no Python API yet |
| **Parameter references** | `$radius` | Consistent with existing YAML parameter syntax |
| **2D validation** | Error on out-of-plane variables | Prevent confusing mistakes (strict validation) |
| **Initial operators** | `+`, `-`, `*`, `/`, `sqrt` | Minimal set to prove concept, add more later |
| **Parser implementation** | Python `ast.parse()` | Built-in, secure, handles precedence correctly |
| **sqrt syntax** | Function call: `sqrt(...)` | Readable, consistent with mathematical notation |
| **Validation timing** | At YAML load time | Fail fast with clear error messages |

### 2.1 Design Rationale

**Why `ast.parse()` over alternatives?**

| Approach | Pros | Cons | Decision |
|----------|------|------|----------|
| **Python `ast.parse()`** ✅ | • Built-in, no dependencies<br>• Handles precedence correctly<br>• Secure (no code execution)<br>• Standard approach | • Slightly more complex implementation | **CHOSEN** |
| **Regex/string parsing** | • Full control<br>• Minimal code | • Must implement operator precedence<br>• Complex parentheses handling<br>• Error-prone | Rejected |
| **SymPy or similar** | • Most robust<br>• Symbolic math features | • Heavy dependency<br>• Overkill for our needs | Rejected |
| **Direct `eval()`** | • Simplest implementation | • **SECURITY RISK**<br>• Cannot validate safely | Rejected |

**Why start with minimal operators?**

1. **Prove the concept** - 5 operators are enough to create spheres, circles, tori
2. **Easier testing** - Fewer operations = more thorough validation
3. **Incremental complexity** - Add `abs`, `min`, `max` when needed for real use cases
4. **Follows existing pattern** - TorchCAD started simple (sphere, box) and expanded

**Comparison with libfive and nTop:**

| Feature | libfive | nTop | TorchCAD Formula |
|---------|---------|------|-----------------|
| **Interface** | Python/Scheme code | Visual blocks | YAML strings |
| **Operators** | Full set (~20 ops) | Math blocks | Minimal (5 ops, expand later) |
| **Target user** | Developers | Engineers/designers | LLM-friendly, human-readable |
| **Extensibility** | Write any expression | Limited to blocks | Start simple, expand based on need |
| **Security** | Code execution | Proprietary/closed | AST validation, no eval |

**Key insight from research:**
- **libfive**: Showed operator overloading works well for building expression trees
- **nTop**: Showed visual programming is user-friendly but limiting
- **TorchCAD**: YAML strikes middle ground - text-based (LLM-friendly) but structured (safe)

**Security Considerations:**

```python
# ❌ NEVER DO THIS (code injection risk)
eval(user_expression)

# ✅ SAFE APPROACH (what we're implementing)
tree = ast.parse(user_expression, mode="eval")
validate_ast(tree)  # Whitelist only allowed operations
compile_to_pytorch(tree)  # Generate safe PyTorch code
```

**Validation whitelist:**
- ✅ Allowed: `BinOp` (Add, Sub, Mult, Div), `UnaryOp` (USub), `Call` (sqrt), `Name` (x, y, z), `Constant`
- ❌ Rejected: `Import`, `Attribute`, `Subscript`, `Lambda`, etc.

**Edge Cases to Handle:**

| Case | Behavior | Rationale |
|------|----------|-----------|
| Division by zero | Let PyTorch handle (returns inf/nan) | Standard behavior, user can debug |
| `sqrt(-1)` | Let PyTorch handle (returns nan) | Standard behavior for invalid input |
| Unknown variable | Error at parse time | Fail fast with clear message |
| Typo in function | Error at parse time | "Unknown function 'sqt', did you mean 'sqrt'?" |
| Empty expression | Error at parse time | "Expression cannot be empty" |
| Missing parameter | Error at substitution | "Unknown parameter '$radiuss'" (existing behavior) |

---

## 3. Implementation Details

### 3.1 Expression Parser (`torchcad/expression.py`) - NEW FILE

**Purpose:** Parse string expressions into PyTorch SDF functions using a four-phase pipeline.

**Main function signature:**

```python
def parse_expression(
    expression: str,
    params: Dict[str, Tensor],  # Already [B, K] tensors from primitives
    allowed_vars: List[str] = ["x", "y", "z"],
) -> Callable[[Tensor, Dict[str, Tensor]], Tensor]:
    """
    Parse mathematical expression into PyTorch SDF function.

    Args:
        expression: String expression like "sqrt(x*x + y*y) - $radius"
        params: Dict of parameter tensors already in [B, K] format
                (primitives handle ensure_batched_tensor before calling)
        allowed_vars: Which variables are allowed (for 2D validation)

    Returns:
        sdf_fn(points: [N, 3], params: dict) -> [B, N]

    Raises:
        ValueError: If expression invalid or uses disallowed operations
    """
    # Phase 1: Preprocessing
    expr_preprocessed, param_map = preprocess_params(expression, params)

    # Phase 2: AST Validation
    tree = ast.parse(expr_preprocessed, mode="eval")
    validate_ast(tree, param_map, allowed_vars)
    variables_used = detect_variables(tree)

    # Check 2D plane constraints (if allowed_vars != all)
    if len(allowed_vars) < 3:
        for var in variables_used:
            if var not in allowed_vars:
                raise ValueError(
                    f"Variable '{var}' not allowed. Allowed variables: {allowed_vars}"
                )

    # Phase 3: PyTorch Code Generation
    sdf_fn = ast_to_pytorch(tree, param_map)

    return sdf_fn
```

**Phase 1 - Preprocessing:**
```python
def preprocess_params(expression: str, params: dict) -> tuple[str, dict]:
    """
    Replace $param with __param, validate params exist.

    Returns:
        (preprocessed_expr, param_map)
        Example: ("sqrt(x*x) - __radius", {"__radius": "radius"})
    """
    import re

    param_map = {}
    pattern = r"\$([a-zA-Z_][a-zA-Z0-9_]*)"

    # Find all $param_name tokens
    for match in re.finditer(pattern, expression):
        param_name = match.group(1)

        # Validate parameter exists (eager validation)
        if param_name not in params:
            available = list(params.keys())
            raise ValueError(
                f"Unknown parameter '${param_name}'. Available parameters: {available}"
            )

        param_map[f"__{param_name}"] = param_name

    # Replace $param with __param
    expr_preprocessed = re.sub(pattern, r"__\1", expression)

    return expr_preprocessed, param_map
```

**Phase 2 - AST Validation:**
```python
def validate_ast(node: ast.AST, param_map: dict, allowed_vars: list) -> None:
    """
    Recursively validate AST contains only safe operations.

    Whitelist:
        - BinOp: Add, Sub, Mult, Div
        - UnaryOp: USub (negation)
        - Call: sqrt only
        - Name: x, y, z, __param_name
        - Constant: numbers
        - Expression: top-level wrapper

    Raises:
        ValueError: If unsupported operation found
    """
    if isinstance(node, ast.BinOp):
        allowed_ops = (ast.Add, ast.Sub, ast.Mult, ast.Div)
        if not isinstance(node.op, allowed_ops):
            raise ValueError(
                f"Unsupported binary operator: {node.op.__class__.__name__}"
            )
        validate_ast(node.left, param_map, allowed_vars)
        validate_ast(node.right, param_map, allowed_vars)

    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, ast.USub):
            raise ValueError(
                f"Unsupported unary operator: {node.op.__class__.__name__}"
            )
        validate_ast(node.operand, param_map, allowed_vars)

    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Unsupported function call")
        if node.func.id != "sqrt":
            raise ValueError(f"Unsupported function: {node.func.id}")
        if len(node.args) != 1:
            raise ValueError(f"sqrt() takes 1 argument, got {len(node.args)}")
        validate_ast(node.args[0], param_map, allowed_vars)

    elif isinstance(node, ast.Name):
        if node.id in allowed_vars:
            pass  # Valid variable
        elif node.id in param_map:
            pass  # Valid parameter
        else:
            raise ValueError(f"Unknown variable: {node.id}")

    elif isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant type: {type(node.value)}")

    elif isinstance(node, ast.Expression):
        validate_ast(node.body, param_map, allowed_vars)

    else:
        raise ValueError(f"Unsupported operation: {node.__class__.__name__}")


def detect_variables(tree: ast.AST) -> set[str]:
    """Walk AST and collect all variable names (x, y, z)."""
    variables = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in ["x", "y", "z"]:
            variables.add(node.id)
    return variables
```

**Phase 3 - PyTorch Code Generation:**
```python
def ast_to_pytorch(tree: ast.AST, param_map: dict) -> Callable:
    """
    Convert validated AST to executable PyTorch function.

    Returns function: sdf_fn(points: [N, 3], params: dict) -> [B, N]
    """
    # Detect if division used (for warning)
    has_division = any(
        isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
        for node in ast.walk(tree)
    )

    # Build nested evaluation function
    def _build_eval_fn(node: ast.AST):
        """Recursively build evaluation function from AST node."""

        if isinstance(node, ast.BinOp):
            left_fn = _build_eval_fn(node.left)
            right_fn = _build_eval_fn(node.right)

            if isinstance(node.op, ast.Add):
                return lambda coords, params: (
                    left_fn(coords, params) + right_fn(coords, params)
                )
            elif isinstance(node.op, ast.Sub):
                return lambda coords, params: (
                    left_fn(coords, params) - right_fn(coords, params)
                )
            elif isinstance(node.op, ast.Mult):
                return lambda coords, params: (
                    left_fn(coords, params) * right_fn(coords, params)
                )
            elif isinstance(node.op, ast.Div):
                return lambda coords, params: (
                    left_fn(coords, params) / right_fn(coords, params)
                )

        elif isinstance(node, ast.UnaryOp):
            operand_fn = _build_eval_fn(node.operand)
            if isinstance(node.op, ast.USub):
                return lambda coords, params: -operand_fn(coords, params)

        elif isinstance(node, ast.Call):
            arg_fn = _build_eval_fn(node.args[0])
            if node.func.id == "sqrt":
                return lambda coords, params: torch.sqrt(arg_fn(coords, params))

        elif isinstance(node, ast.Name):
            if node.id in ["x", "y", "z"]:
                var_name = node.id
                return lambda coords, params: coords[var_name]
            elif node.id in param_map:
                param_name = param_map[node.id]
                return lambda coords, params: params[param_name]

        elif isinstance(node, ast.Constant):
            value = float(node.value)
            return lambda coords, params: value

        raise RuntimeError(
            f"Unexpected node type during codegen: {node.__class__.__name__}"
        )

    eval_fn = _build_eval_fn(tree.body)

    # Wrap in final SDF function
    def sdf_fn(p: Tensor, params: dict) -> Tensor:
        """
        Evaluate formula SDF.

        Args:
            p: [N, 3] query points
            params: dict of parameters {name: [B, K] tensor}

        Returns:
            [B, N] signed distances
        """
        # Extract coordinates [1, N]
        x = p[:, 0].unsqueeze(0)
        y = p[:, 1].unsqueeze(0)
        z = p[:, 2].unsqueeze(0)

        coords = {"x": x, "y": y, "z": z}

        # Evaluate expression (broadcasting handles [1, N] op [B, 1] → [B, N])
        result = eval_fn(coords, params)

        return result

    # Add division warning if needed
    if has_division:
        sdf_fn.__doc__ += (
            "\n\nWarning: Expression contains division which may "
            "cause gradient instability near zero."
        )

    return sdf_fn
```

**Security considerations:**
- Uses `ast.parse()` with explicit validation - NEVER `eval()`
- Whitelist-only approach (reject everything except allowed operations)
- No code execution risk
- Tested lambda closure semantics

---

### 3.2 Formula Primitives (`torchcad/stdlib/primitives.py`) - MODIFY

**Add two new primitives following existing patterns (sphere, box, etc.):**

#### 3.2.1 `formula3d` - 3D parametric surfaces

```python
def formula3d(expression: str, **params) -> Shape:
    """
    Create 3D shape from mathematical expression.

    The expression defines a signed distance function where:
    - Negative values = inside the shape
    - Zero = on the surface
    - Positive values = outside the shape

    Variables available: x, y, z (3D coordinates)
    Parameters referenced with $param_name syntax

    Args:
        expression: Mathematical expression string.
                   Example: "sqrt(x*x + y*y + z*z) - $radius"
        **params: Parameters (scalars, lists, or [B, K] tensors)

    Returns:
        Shape object with batch_size and plane=None

    Supported operations:
        - Arithmetic: +, -, *, / (unary -)
        - Functions: sqrt()
        - Variables: x, y, z
        - Parameters: $param_name

    Examples:
        >>> # Custom sphere
        >>> s = formula3d(expression="sqrt(x*x + y*y + z*z) - $r", r=1.0)
        >>>
        >>> # Batched parameters
        >>> radii = torch.linspace(0.5, 2.0, 10).unsqueeze(1)  # [10, 1]
        >>> s_batch = formula3d(expression="sqrt(x*x + y*y + z*z) - $r", r=radii)
        >>> s_batch.batch_size  # 10

    Note:
        Parameters are fixed at Shape creation time. To evaluate with
        different parameters, create a new Shape or use CADProgram.with_params().

    Raises:
        ValueError: If expression is invalid or uses unsupported operations
    """
    from ..expression import parse_expression
    from ..utils import ensure_batched_tensor, get_batch_size, broadcast_to_batch_size

    # Convert params to [B, K] tensors (like sphere/box do)
    params_t = {}
    for name, value in params.items():
        params_t[name] = ensure_batched_tensor(value, vec_size=1)

    # Determine batch size (all params must have compatible batch sizes)
    if params_t:
        batch_size = get_batch_size(*params_t.values(), vec_size=1)
        # Broadcast all params to target batch size
        for name in params_t:
            params_t[name] = broadcast_to_batch_size(params_t[name], batch_size)
    else:
        # No parameters - unbatched
        batch_size = 1

    # Parse expression → returns sdf_fn(points, params_dict)
    sdf_fn_parametric = parse_expression(
        expression=expression, params=params_t, allowed_vars=["x", "y", "z"]
    )

    # Close over params to match Shape's interface: sdf_fn(points) -> [B, N]
    def sdf_fn(p: Tensor) -> Tensor:
        """[N, 3] → [B, N]"""
        return sdf_fn_parametric(p, params_t)

    return Shape(sdf_fn, batch_size=batch_size, plane=None)
```

#### 3.2.2 `formula2d` - 2D parametric curves

```python
def formula2d(expression: str, plane: str, **params) -> Shape:
    """
    Create 2D shape from mathematical expression.

    Similar to formula3d but:
    - Requires 'plane' parameter (xy, xz, or yz)
    - Expression must only use in-plane variables
    - Out-of-plane variable usage raises error

    Args:
        expression: Mathematical expression string.
                   Example: "sqrt(x*x + y*y) - $radius"
        plane: Which plane the 2D shape lies in ('xy', 'xz', or 'yz')
        **params: Parameters (scalars, lists, or [B, K] tensors)

    Returns:
        Shape object with batch_size and plane=plane

    Examples:
        >>> # Custom circle in XY plane
        >>> c = formula2d(
        ...     expression="sqrt(x*x + y*y) - $r",
        ...     plane='xy',
        ...     r=1.0
        ... )
        >>>
        >>> # This raises error (z not allowed in XY plane)
        >>> bad = formula2d(
        ...     expression="sqrt(x*x + y*y + z*z) - $r",
        ...     plane='xy',
        ...     r=1.0
        ... )
        ... # ValueError: Variable 'z' not allowed. Allowed variables: ['x', 'y']

    Note:
        Parameters are fixed at Shape creation time. To evaluate with
        different parameters, create a new Shape or use CADProgram.with_params().

    Raises:
        ValueError: If plane invalid or expression uses out-of-plane variables
    """
    from ..expression import parse_expression
    from ..utils import ensure_batched_tensor, get_batch_size, broadcast_to_batch_size

    # Validate plane
    _validate_plane(plane, "formula2d")

    # Determine which variables are allowed based on plane
    plane_vars = {
        "xy": ["x", "y"],
        "xz": ["x", "z"],
        "yz": ["y", "z"],
    }
    allowed_vars = plane_vars[plane]

    # Convert params to [B, K] tensors
    params_t = {}
    for name, value in params.items():
        params_t[name] = ensure_batched_tensor(value, vec_size=1)

    # Determine batch size
    if params_t:
        batch_size = get_batch_size(*params_t.values(), vec_size=1)
        for name in params_t:
            params_t[name] = broadcast_to_batch_size(params_t[name], batch_size)
    else:
        batch_size = 1

    # Parse expression (validates plane constraints automatically)
    sdf_fn_parametric = parse_expression(
        expression=expression,
        params=params_t,
        allowed_vars=allowed_vars,  # Only in-plane variables allowed
    )

    # Close over params
    def sdf_fn(p: Tensor) -> Tensor:
        """[N, 3] → [B, N]"""
        return sdf_fn_parametric(p, params_t)

    return Shape(sdf_fn, batch_size=batch_size, plane=plane)
```

**Key implementation notes:**
1. Follows existing primitive patterns (circle, rectangle)
2. Uses `_validate_plane()` for 2D shapes
3. Handles batching identically to formula3d
4. Plane constraint validation happens in parse_expression() via allowed_vars
5. Returns `Shape(sdf_fn, batch_size, plane)`

---

### 3.3 YAML Integration (`torchcad/program.py`) - MODIFY

**Add dispatch in `_build_single_shape()` method:**

```python
# Around line 240-250, add after existing primitives:

# === Formula Primitives ===
elif shape_type == "formula3d":
    return primitives.formula3d(**shape_def)

elif shape_type == "formula2d":
    return primitives.formula2d(**shape_def)
```

**Update the error message in the `else` block:**
```python
supported = [
    # 3D primitives
    "sphere",
    "box",
    "box_sharp",
    # 2D primitives
    "circle",
    "rectangle",
    "rectangle_sharp",
    # Formula primitives
    "formula3d",
    "formula2d",  # <-- ADD THESE
    # Boolean operations
    "union",
    "intersection",
    "difference",
    # ... etc
]
```

---

### 3.4 Exports (`torchcad/stdlib/__init__.py`) - MODIFY

```python
from .primitives import (
    # 3D primitives
    sphere,
    box,
    box_sharp,
    # 2D primitives
    circle,
    rectangle,
    rectangle_sharp,
    # Formula primitives
    formula3d,  # <-- ADD
    formula2d,  # <-- ADD
)
```

---

## 4. File Changes Summary

| File | Change Type | Description |
|------|-------------|-------------|
| `torchcad/expression.py` | **NEW** | Expression parser using `ast.parse()` |
| `torchcad/stdlib/primitives.py` | **MODIFY** | Add `formula3d()` and `formula2d()` functions |
| `torchcad/stdlib/__init__.py` | **MODIFY** | Export new formula primitives |
| `torchcad/program.py` | **MODIFY** | Add dispatch for formula3d/formula2d |
| `examples/core/yaml/formula_sphere.yaml` | **NEW** | Example: sphere using formula3d |
| `examples/core/yaml/formula_circle.yaml` | **NEW** | Example: circle using formula2d |
| `examples/core/yaml/formula_torus.yaml` | **NEW** | Example: torus using formula3d |
| `tests/test_formula.py` | **NEW** | Comprehensive formula tests |

---

## 5. Testing Plan

**Test file:** `tests/test_formula.py` (single file for all formula tests)

### 5.1 Success Cases - Core Functionality
**Goal:** Verify expressions parse and evaluate correctly

- ✓ Simple expression: `"x - $radius"` evaluates to correct SDF values
- ✓ Multi-variable: `"sqrt(x*x + y*y + z*z) - $r"` (sphere)
- ✓ All operators: `+`, `-`, `*`, `/`, unary `-`, `sqrt()`
- ✓ Operator precedence: `"x + y * z"` vs `"(x + y) * z"`
- ✓ Numeric constants: `"x - 2.0"`, `"x * 3 + 1"`
- ✓ Multiple parameters: `"sqrt(x*x + y*y) - $r + $offset"`
- ✓ Complex expressions: Torus formula with nested sqrt

### 5.2 Success Cases - 2D Formulas
**Goal:** Verify 2D plane handling works correctly

- ✓ `formula2d` in XY plane: `"sqrt(x*x + y*y) - $r"` (circle)
- ✓ Different planes: XZ, YZ formulas work
- ✓ Z-coordinate ignored in XY plane (same SDF regardless of z value)
- ✓ 2D formula can be extruded to 3D

### 5.3 Error Cases - Validation
**Goal:** Ensure clear error messages for invalid inputs

- ✓ Syntax error: `"x +"` → clear parse error
- ✓ Unknown parameter: `"x - $radiuss"` → suggests available params
- ✓ Unknown function: `"sin(x)"` → lists supported functions
- ✓ Unknown variable: `"x + w"` → lists valid variables (x, y, z)
- ✓ Out-of-plane variable: `"sqrt(x*x + z*z)"` with `plane='xy'` → explains constraint
- ✓ Invalid plane: `plane='ab'` → lists valid planes
- ✓ Empty expression: `""` → meaningful error
- ✓ Invalid param name: `$my-radius` → explains naming rules

### 5.4 Batching Support
**Goal:** Verify batch-native parameter handling

- ✓ Batched parameter: `radius=torch.linspace(0.5, 2.0, 5).unsqueeze(1)` → output `[5, N]`
- ✓ Multiple batched params with broadcasting: `[B, 1]` and `[1, 1]` → broadcasts correctly
- ✓ Batch size mismatch detection: `[3, 1]` and `[5, 1]` → error
- ✓ Compare with equivalent primitive: `formula3d("sqrt(x*x+y*y+z*z)-$r", r=1.0)` matches `sphere(radius=1.0)`

### 5.5 Integration Tests
**Goal:** Verify formulas work with rest of TorchCAD

- ✓ YAML loading: Load `examples/core/yaml/formula_sphere.yaml` successfully
- ✓ Mesh extraction: Formula shapes mesh correctly (skimage + flexicubes)
- ✓ Boolean operations: Union of formula + primitive works
- ✓ Transforms: `translate()`, `rotate()`, `mirror()` with formula shapes
- ✓ Multi-body output: Multiple formula shapes in same YAML
- ✓ Visualization: `prog.visualize()` displays formula meshes

### 5.6 Special Cases
**Goal:** Handle edge cases correctly

- ✓ Division by zero: Returns inf/nan (PyTorch default behavior)
- ✓ Negative sqrt: Returns nan (documented behavior)
- ✓ Very long expressions: Parser handles deeply nested formulas
- ✓ Parameter with value zero: `radius=0.0` works correctly
- ✓ No parameters: Expression like `"x + y + z"` (constants only)

### 5.7 Test Organization
Each test follows pattern:
1. Create shape with `formula3d()` or `formula2d()`
2. Evaluate at known test points
3. Assert expected SDF values or shapes
4. For errors: use `try/except` and verify error message content

**Example test structure:**

```python
def test_formula3d_sphere():
    """Test formula3d creates correct sphere SDF."""
    from torchcad.stdlib import formula3d

    s = formula3d(expression="sqrt(x*x + y*y + z*z) - $r", r=1.0)

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside
            [1.0, 0.0, 0.0],  # Surface
            [2.0, 0.0, 0.0],  # Outside
        ]
    )

    sdf = s(points)

    assert torch.isclose(sdf[0, 0], torch.tensor(-1.0), atol=1e-5)
    assert torch.isclose(sdf[0, 1], torch.tensor(0.0), atol=1e-5)
    assert torch.isclose(sdf[0, 2], torch.tensor(1.0), atol=1e-5)
```

---

## 6. Example YAML Files

### 6.1 `examples/core/yaml/formula_sphere.yaml` - NEW

```yaml
name: formula_sphere
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-2.0, 2.0]
  resolution: 512

params:
  radius: 1.0

shapes:
  custom_sphere:
    type: formula3d
    expression: "sqrt(x*x + y*y + z*z) - $radius"

output: custom_sphere
```

### 6.2 `examples/core/yaml/formula_circle.yaml` - NEW

```yaml
name: formula_circle
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-2.0, 2.0]
  resolution: 512

params:
  radius: 1.0

shapes:
  custom_circle:
    type: formula2d
    plane: xy
    expression: "sqrt(x*x + y*y) - $radius"

output: custom_circle
```

### 6.3 `examples/core/yaml/formula_torus.yaml` - NEW

```yaml
name: formula_torus
bounds:
  x: [-3.0, 3.0]
  y: [-3.0, 3.0]
  z: [-1.5, 1.5]
  resolution: 512

params:
  major_radius: 2.0
  minor_radius: 0.5

shapes:
  torus:
    type: formula3d
    expression: "sqrt((sqrt(x*x + y*y) - $major_radius) * (sqrt(x*x + y*y) - $major_radius) + z*z) - $minor_radius"

output: torus
```

### 6.4 `examples/core/yaml/formula_box.yaml` - NEW

```yaml
name: formula_box
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-2.0, 2.0]
  resolution: 512

params:
  size: 1.0

shapes:
  # Box using Chebyshev distance (sharp corners)
  custom_box:
    type: formula3d
    # Note: This requires abs() and max() functions
    # For now, this is a placeholder showing what's possible
    # Initial implementation only supports +, -, *, /, sqrt
    expression: "sqrt(x*x + y*y + z*z) - $size"  # Actually a sphere for now

output: custom_box
```

---

## 7. Verification & Testing

### 7.1 Manual Testing Steps

After implementation:

```bash
# 1. Activate environment
cd /Users/taebersold/Code/TorchCAD
source .venv/bin/activate

# 2. Run formula tests
python tests/test_formula.py

# 3. Test YAML loading
python -c "
from torchcad import CADProgram
prog = CADProgram.load('examples/core/yaml/formula_sphere.yaml')
print(prog)
"

# 4. Test mesh extraction
python -c "
from torchcad import CADProgram
prog = CADProgram.load('examples/core/yaml/formula_sphere.yaml')
mesh = prog.mesh(backend='skimage')
prog.visualize(mesh)
"

# 5. Run all tests
python tests/test_mvp.py
```

### 7.2 Expected Outputs

- ✓ All tests pass
- ✓ Formula shapes load from YAML without errors
- ✓ Mesh extraction produces valid geometry
- ✓ Visualization shows correct shapes
- ✓ 2D formulas reject out-of-plane variables with clear error

---

## 8. Future Enhancements (Not in Initial Implementation)

### Phase 2: Additional Operators
- `abs()` - absolute value
- `min()`, `max()` - for CSG-style operations
- `^` - power operator (alternative to repeated multiplication)

### Phase 3: Trigonometry
- `sin()`, `cos()`, `tan()` - for TPMS (gyroid, etc.)
- `atan2()` - for polar coordinates

### Phase 4: Batching Support
- Support batched parameters in formulas
- Example: `formula3d(expression="...", r=torch.linspace(0.5, 2.0, 10).unsqueeze(1))`

### Phase 5: Python API
- Add operator overloading for Python expressions
- Example: `x, y, z = Variables(); shape = (x**2 + y**2 + z**2).sqrt() - 1`

### Phase 6: Advanced Features
- Constants: `pi`, `e`
- Conditionals: `if()` for piecewise functions
- Vector operations: `norm()`, `dot()`, `cross()`

---

## 9. Key Design Principles

1. **Security first**: Never use `eval()`, always use AST validation
2. **Fail fast**: Validate expressions at YAML load time, not at evaluation
3. **Clear errors**: Every error includes what's wrong and how to fix it
4. **Follow patterns**: Match existing primitive implementation patterns exactly
5. **Consistency**: Use `$param` syntax matching rest of YAML
6. **Simplicity**: Start minimal (5 operators), add more based on actual need
7. **Testability**: Every feature has corresponding test cases

---

## 10. Success Criteria

Implementation is complete when:

- ✅ All test cases pass
- ✅ Can define sphere using `formula3d`
- ✅ Can define circle using `formula2d`
- ✅ 2D formulas reject out-of-plane variables
- ✅ Parameter substitution works with `$param`
- ✅ Expressions load from YAML
- ✅ Mesh extraction works
- ✅ Clear error messages for invalid expressions
- ✅ No security vulnerabilities (no eval, validated AST only)
- ✅ Documentation updated (README.md)
- ✅ Example YAML files provided

---

**Estimated Implementation Time:** 4-6 hours
- Expression parser: 2-3 hours
- Primitives & integration: 1 hour
- Tests: 1-2 hours
- Examples & docs: 30 minutes

**Next Steps:**
1. Review this plan with user
2. Clarify any open questions
3. Begin implementation with `expression.py`
