"""Run the TorchCAD GUI: ``python -m torchcad.gui [YAML] [--resolution N]``.

With no argument, opens an empty viewer; pick a YAML from the file tree (rooted at
the current directory) or via the Open… dialog. Passing a YAML path opens it on
launch. Resolution and remesh controls also live in the top toolbar.
"""

from __future__ import annotations

import argparse

from .app import run_gui


def main() -> None:
    parser = argparse.ArgumentParser(prog="torchcad.gui")
    parser.add_argument(
        "yaml", nargs="?", default=None, help="TorchCAD YAML program to open on launch"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="final resolution of the Mesh and Points modes (default 256; Feature mesh starts at 64)",
    )
    args = parser.parse_args()
    run_gui(args.yaml, resolution=args.resolution)


if __name__ == "__main__":
    main()
