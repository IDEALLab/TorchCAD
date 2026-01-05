"""Registry invariant: every Shape-wrapping op declares a DATUM_POLICY.

Each entry in ``SHAPE_LOADERS`` whose factory takes a Shape-typed argument must
declare a module-level ``DATUM_POLICY`` in {"propagate", "merge", "drop"}.
Primitives (no Shape argument) are exempt. A missing or invalid policy means the
op silently fails to transport/merge/drop datums -- so this test fails.

Run with: python -m pytest tests/core/test_datum_registry.py -v
"""

import importlib
import importlib.util
import sys

from torchcad.loader import SHAPE_LOADERS, is_shape

VALID_POLICIES = {"propagate", "merge", "drop"}


def _load_all_shape_modules() -> None:
    """Import the modules that register shapes (mirrors CADProgram.__init__)."""
    modules = [
        "torchcad.stdlib.neural_primitives",
        "torchcad.stdlib.primitives",
        "torchcad.stdlib.operations",
    ]
    # Aero ops register only when the [aero] extras (neuralfoil) are installed.
    if importlib.util.find_spec("neuralfoil") is not None:
        modules.insert(0, "torchcad.extralib.aero.cst")
    for module in modules:
        importlib.import_module(module)


def test_every_shape_op_declares_datum_policy() -> None:
    """All loaders with a Shape-typed arg declare a valid DATUM_POLICY."""
    _load_all_shape_modules()

    checked = []
    offenders: dict[str, object] = {}
    for name, loader in SHAPE_LOADERS.items():
        # is_shape mirrors deserialize_arg's predicate (loader.py).
        if not any(is_shape(annotation) for _, annotation in loader.args.all()):
            continue  # primitive / curve-only factory: exempt
        # One op per module, so __module__ -> policy is unambiguous.
        module = sys.modules[loader.shape_factory.__module__]
        policy = getattr(module, "DATUM_POLICY", None)
        checked.append(name)
        if policy not in VALID_POLICIES:
            offenders[name] = policy

    assert checked, "No Shape-wrapping ops were found -- module loading is broken."
    assert not offenders, (
        f"Shape-wrapping ops missing a valid module-level DATUM_POLICY "
        f"(one of {sorted(VALID_POLICIES)}): {offenders}. "
        f'Add `DATUM_POLICY = "propagate"|"merge"|"drop"` to each op\'s module.'
    )
