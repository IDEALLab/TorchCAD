"""Suite-wide pytest options.

--incr-verify (or TORCHCAD_INCR_VERIFY=1 in the environment): every incremental trace (on by default,
compiler/frontend/incremental.py) is also traced fresh and compared. A difference is a test error here,
not a warning (the library warns and uses the fresh result). CI runs the compiler tests once this way.

--compiler-strict (or TORCHCAD_COMPILER_STRICT=1): the compiler's eager-fallback warning ("torchcad.compiler:
<reason>; ... eager TorchCAD", from dispatch.warn_fallback and compiler.compile) is a test error. Tests that
expect a fallback catch it with pytest.warns. The library warns once per reason per process; in strict mode
that memory is cleared before each test, so every test that falls back fails.

@pytest.mark.cuda: the test needs a CUDA GPU; it is skipped without one (select with -m cuda).
"""

import os
from collections.abc import Iterator

import pytest

VERIFY_ENV = "TORCHCAD_INCR_VERIFY"
VERIFY_WARNING = "error:incremental trace differs from a fresh trace:UserWarning"
STRICT_ENV = "TORCHCAD_COMPILER_STRICT"
# The message is a regex matched at its start; both fallback warnings start "torchcad.compiler: ".
STRICT_WARNING = "error:torchcad\\.compiler:UserWarning"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--incr-verify",
        action="store_true",
        help="check every incremental trace against a fresh trace; a difference fails the test",
    )
    parser.addoption(
        "--compiler-strict",
        action="store_true",
        help="a compiler fallback to eager TorchCAD (its UserWarning) fails the test",
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--incr-verify"):
        os.environ[VERIFY_ENV] = "1"
    if os.environ.get(VERIFY_ENV) == "1":
        config.addinivalue_line("filterwarnings", VERIFY_WARNING)
    if config.getoption("--compiler-strict"):
        os.environ[STRICT_ENV] = "1"
    if os.environ.get(STRICT_ENV) == "1":
        config.addinivalue_line("filterwarnings", STRICT_WARNING)


@pytest.fixture(autouse=True)
def _fallback_warns_every_test() -> Iterator[None]:
    """Strict mode: forget the fallback reasons warned so far, so each test warns (and fails) again."""
    if os.environ.get(STRICT_ENV) == "1":
        from torchcad.compiler import dispatch

        dispatch._warned.clear()
    yield


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip tests marked cuda when there is no CUDA GPU."""
    import torch

    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="needs CUDA")
    for item in items:
        if item.get_closest_marker("cuda"):
            item.add_marker(skip)


def pytest_report_header(config: pytest.Config) -> list[str]:
    lines = []
    if os.environ.get(VERIFY_ENV) == "1":
        lines.append("incremental trace verify: on")
    if os.environ.get(STRICT_ENV) == "1":
        lines.append("compiler strict (fallback = error): on")
    return lines
