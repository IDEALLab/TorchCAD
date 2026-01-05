# Third-Party Notices

TorchCAD (LGPL-3.0-or-later, with a commercial license option; see
[LICENSE](LICENSE)) includes code derived from the
third-party projects listed below. Each is distributed under its own license,
reproduced verbatim here. The derived code is restructured into pure, batched,
autograd-friendly torch but follows the upstream algorithms and, for NeuralFoil,
loads the upstream-trained network weights at runtime.

The vendored code lives under `torchcad/extralib/aero/`; see
[`torchcad/extralib/README.md`](torchcad/extralib/README.md) for the exact
file-by-file mapping of what is ported versus original.

---

## AeroSandbox

- Project: https://github.com/peterdsharpe/AeroSandbox
- Used in: `torchcad/extralib/aero/aerosandbox/` — torch port of the
  vortex-lattice method and its horseshoe singularity.

```
MIT License

Copyright (c) 2019-2023 Peter Sharpe

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## NeuralFoil

- Project: https://github.com/peterdsharpe/NeuralFoil
- Used in: `torchcad/extralib/aero/neuralfoil/` — torch port of the NeuralFoil
  forward pass. Network weights are not vendored; they are loaded at runtime
  from the installed upstream `neuralfoil` package (the `[aero]` extra).

```
MIT License

Copyright (c) 2023-2023 Peter Sharpe

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## dualmc (manifold dual marching cubes tables)

- Project: https://github.com/dominikwodniok/dualmc
- Used in: `torchcad/sparsedmc/tables.py` (`_DUAL_POINTS_LIST`, the manifold-DMC rule behind
  `_PROBLEMATIC_CONFIGS`), shared by the `sparse-dmc` and `octree` mesh backends.
  `_DUAL_POINTS_LIST` equals dualmc's `dualPointsList` after relabelling dualmc's corners and edges to
  the Bourke numbering used here (checked case by case). `_PROBLEMATIC_CONFIGS` uses the same encoding
  and neighbour rule as dualmc's `problematicConfigs` (Wenger's manifold DMC) but is not a relabelled
  copy of it. The diso project (CC BY-NC 4.0), named in an older comment, has no `dualPointsList`, and
  its `problematicConfigs` is dualmc's table, which differs from ours; no diso data was found in the tables.

```
BSD 3-Clause License

Copyright (c) 2017, Dominik Wodniok
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## Lucide

- Project: https://lucide.dev (lucide-static 0.460.0)
- Used in: `torchcad/gui/icons/` — unmodified SVG icons for the GUI ribbon.

```
ISC License

Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2022 as part of Feather (MIT). All other copyright (c) for Lucide are held by Lucide Contributors 2022.

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```

---

## qpax

- Project: https://github.com/kevin-tracy/qpax (commit a5721f8889d8)
- Used in: `torchcad/constraints/qp.py`, a batched PyTorch port of the primal-dual interior point
  method in `qpax/explicit/pdip.py` (start point, reduced KKT system, Mehrotra predictor-corrector).
  Changed: PyTorch instead of JAX, batched with masks, a fixed iteration count, hand-written Cholesky.
- Copyright 2026 The qpax developers. Licensed under the Apache License, Version 2.0:
  https://www.apache.org/licenses/LICENSE-2.0

## qpth (OptNet)

- Project: https://github.com/locuslab/qpth (commit 528e9f629c7d)
- Used in: `torchcad/constraints/qp.py`, the padding of unused inequality rows and the batched form
  follow `qpth/solvers/pdipm/batch.py`.
- Licensed under the Apache License, Version 2.0: https://www.apache.org/licenses/LICENSE-2.0
