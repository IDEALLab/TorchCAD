# This file is a torch port of NeuralFoil (https://github.com/peterdsharpe/NeuralFoil),
# Copyright (c) 2023 Peter Sharpe, MIT License. See THIRD_PARTY_NOTICES.md at the repository root.
"""Torch port of the NeuralFoil airfoil analysis network.

Mirrors the structure of the upstream `neuralfoil` PyPI package. Weights load
at runtime from the installed numpy package via importlib.resources; no
vendored binaries. Forward-pass math is pure torch with autograd flowing
through Kulfan parameters, alpha, Re, and transition controls to all 198 NF
output fields.

Public entry points:
    - `predict_aero`: one-shot function call matching NF's
      `get_aero_from_kulfan_parameters` signature.
    - `NeuralFoil`: `nn.Module` that loads weights once and is reusable
      across calls; supports `.to(device)`.
"""

from .main import NeuralFoil as NeuralFoil
from .main import predict_aero as predict_aero
