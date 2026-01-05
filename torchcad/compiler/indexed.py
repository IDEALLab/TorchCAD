"""Indexed field: each point is evaluated for its own slot, a (body, design) pair.

The program's [B, P] param buffer is shared by all bodies. Point i reads body slot_body[slot[i]]
and param row slot_design[slot[i]]. This is what a mesher needs when every design has its own cells.

CUDA: the body tapes are emitted as device functions (the fused emitter: emit_cuda.block in a
function scope) and called by small kernels here, or inlined by other kernels (the octree mesher)
through IndexedProgram.device_functions(). Param-only values run once per design in the
prologue kernel (passes.split_uniform_blocks over all bodies), as in the field kernels.

Device functions (all take the point x, y, z, the param row pointer params (the ext buffer of the
split, or the params), the design b and the row width n_params):
- tk_slot_value(body, x, y, z, params, b, n_params, &f)
- tk_slot_value_grad(body, ..., &f, g[3])                 forward mode (ad.forward), else reverse
- tk_slot_param_vjp(body, ..., seed, gp[TK_P])            seed * d f / d params (slots 0..P-1)
- tk_slot_bound(body, ..., r, f[2])                       enclosure on the box (centre x, y, z, half-diagonal r):
                                                          |field - f[0]| <= f[1] * r (compiler.bounds)

CUDA only: on CPU and MPS the meshers use the eager slot field (octree.fields.EagerSlotField).
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache, cached_property

import torch
from torch import Tensor

from torchcad.compiler import subtrees
from torchcad.compiler.ad import forward, point_seeds, reverse, vjp
from torchcad.compiler.backends.cuda import emit as emit_cuda
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.bounds.enclosure import enclosure
from torchcad.compiler.ir import Tape, keep_outputs
from torchcad.compiler.kernels import blocks
from torchcad.compiler.passes import Split, cse, split_uniform_blocks, tape_cost

WARP = 32
EVAL_KERNELS = ("idx_value", "idx_value_grad", "idx_bound")
VJP_KERNELS = ("idx_param_vjp", "idx_sum_partials")
SHARED_SPLIT = True  # value_grad and bound blocks move their param-only values into the shared prologue too


def _function(
    name: str,
    parts: list[tuple[Tape, dict[str, str]]],
    extra_args: str = "",
    seed: str | None = None,
) -> list[str]:
    """A __device__ function that runs tapes (each in its own scope) for one point (args: see the module docstring).

    Args:
        name: Function name.
        parts: (tape, output name -> C lvalue) per code block.
        extra_args: More C parameters after n_params.
        seed: C expression of local slot 0 (the VJP seed), or None if no tape reads locals.
    """
    lines = [
        (
            f"__device__ __noinline__ void {name}(scalar_t x, scalar_t y, scalar_t z, const scalar_t* params, int b,"
            f" int n_params{extra_args}) {{"
        ),
        "  const scalar_t points[3] = {x, y, z};",
        "  const int pi = 0;",
    ]
    if seed is not None:
        lines.append(f"  scalar_t loc[1] = {{{seed}}};")
    for tape, targets in parts:
        lines += emit_cuda.block(tape, targets)
    return lines + ["}"]


def _dispatch(
    name: str, n_bodies: int, extra_params: str, extra_args: str
) -> list[str]:
    """tk_slot_<name>(body, ...): switch over the bodies' functions."""
    lines = [
        (
            f"__device__ __forceinline__ void tk_slot_{name}(int body, scalar_t x, scalar_t y, scalar_t z,"
            f" const scalar_t* params, int b, int n_params{extra_params}) {{"
        ),
        "  switch (body) {",
    ]
    lines += [
        f"    case {k}: tk_{name}_{k}(x, y, z, params, b, n_params{extra_args}); break;"
        for k in range(n_bodies)
    ]
    return lines + ["  }", "}"]


def _relocatable(
    kind: str,
    parts: list[tuple[Tape, dict[str, str]]],
    seed: str | None,
    max_instrs: int | None = None,
) -> "DeviceFunction":
    """A body function (see _function) named tk_<kind>_<hash of its text>.

    With max_instrs, a code block longer than that is cut into segments (compiler/subtrees.py): the function
    calls the segment functions in order (they pass values through its loc array), then runs the last segment.
    """
    if max_instrs is None or all(len(t.instrs) <= max_instrs for t, _ in parts):
        lines = _function("@", parts, _KIND_ARGS[kind][0], seed)
        callees: tuple[DeviceFunction, ...] = ()
    else:
        mains, calls, slot = [], [], 1
        for tape, targets in parts:
            segments, last, slot = (
                subtrees.split(tape, max_instrs, slot)
                if len(tape.instrs) > max_instrs
                else ([], tape, slot)
            )
            calls.append([_segment(t) for t in segments])
            mains.append((last, targets))
        callees = tuple(c for part in calls for c in part)
        lines = _function("@", [], _KIND_ARGS[kind][0], None)[:-1]
        lines += [
            f"  scalar_t loc[{slot}];",
            f"  loc[0] = {seed if seed is not None else '(scalar_t)0'};",
        ]
        for part_calls, (tape, targets) in zip(calls, mains):
            lines += [
                f"  {c.name}(x, y, z, params, b, n_params, loc);" for c in part_calls
            ]
            lines += emit_cuda.block(tape, targets)
        lines.append("}")
        parts = mains
    name = f"tk_{kind}_" + hashlib.sha1("\n".join(lines).encode()).hexdigest()[:16]
    lines[0] = lines[0].replace("@", name, 1)
    return DeviceFunction(name, tuple(lines), tuple(t for t, _ in parts), callees)


def _segment(tape: Tape) -> "DeviceFunction":
    """tk_segment_<hash>(x, y, z, params, b, n_params, loc): reads its inputs from loc, writes its outputs s<slot>."""
    targets = {name: f"loc[{name[1:]}]" for name, _ in tape.outputs}
    lines = _function("@", [(tape, targets)], ", scalar_t* loc")
    name = "tk_segment_" + hashlib.sha1("\n".join(lines).encode()).hexdigest()[:16]
    lines[0] = lines[0].replace("@", name, 1)
    return DeviceFunction(name, tuple(lines), (tape,))


def _relocatable_dispatch(
    name: str, extra_params: str, calls: list[list[tuple["DeviceFunction", str]]]
) -> list[str]:
    """tk_slot_<name>(body, ...), extern: each case calls its body's functions (with their args) in order."""
    lines = [
        (
            f"__device__ void tk_slot_{name}(int body, scalar_t x, scalar_t y, scalar_t z,"
            f" const scalar_t* params, int b, int n_params{extra_params}) {{"
        )
    ]
    lines.append("  switch (body) {")
    for k, body in enumerate(calls):
        text = " ".join(
            f"{f.name}(x, y, z, params, b, n_params{args});" for f, args in body
        )
        lines.append(f"    case {k}: {text} break;")
    return lines + ["  }", "}"]


# kind -> (extra C parameters, extra call arguments) of tk_<kind>_* and tk_slot_<kind>
_KIND_ARGS = {
    "value": (", scalar_t* f", ", f"),
    "value_grad": (", scalar_t* f, scalar_t* g", ", f, g"),
    "bound": (", scalar_t r, scalar_t* f", ", r, f"),
    "param_vjp": (", scalar_t seed, scalar_t* gp", ", seed, gp"),
}


@dataclass(frozen=True)
class DeviceFunction:
    """One body's __device__ function of one kind, for separate (relocatable) compiles.

    Attributes:
        name: tk_<kind>_<hash of the text>: equal functions get equal names, a changed one a new name.
        lines: C lines of the definition (extern linkage, so other modules call it).
        tapes: Tapes of its code blocks (their item tables must be declared in the same source).
    """

    name: str
    lines: tuple[str, ...]
    tapes: tuple[Tape, ...]
    callees: tuple[
        "DeviceFunction", ...
    ] = ()  # subtree functions it calls (declared before it)

    @property
    def declaration(self) -> str:
        """C declaration (for a source that calls it)."""
        return self.lines[0].removesuffix(" {") + ";"


@dataclass(frozen=True)
class IndexedProgram:
    """Body tapes of one program and their CUDA sources.

    Attributes:
        tapes: One single-output tape per body, all on the same [B, P] param buffer.
    """

    tapes: tuple[Tape, ...]

    @cached_property
    def options(self) -> tuple[bool, int]:
        """(SHARED_SPLIT, runtime_cuda.HOIST_MIN_COST) of this program, read once (part of its compile cache keys)."""
        return SHARED_SPLIT, runtime_cuda.HOIST_MIN_COST

    @cached_property
    def prepared(self) -> tuple[tuple[Tape, ...], Split | None]:
        """(value main tapes, split): the value blocks of all bodies after CSE, and the one shared prologue."""
        return self._split[0], self._split[3]

    @cached_property
    def _unsplit(
        self,
    ) -> tuple[
        tuple[Tape, ...],
        tuple[tuple[tuple[Tape, dict[str, str]], ...], ...],
        tuple[tuple[Tape, frozenset[str]], ...],
    ]:
        """Per body, before the uniform split: value tape (CSE), value_grad blocks, (bound tape, unbounded ops).

        AD and bounds run on the unsplit body tape: the main tapes of a split can hold loops with per-design
        item tables, which have no AD and no bound (macros.loop). value_grad: forward mode (one pass, three
        tangents); reverse mode for tapes with an op without a tangent rule (iterate, template calls): one
        block (f from the reverse tape's forward sweep) or the value block, then the gradient block.
        """
        values = tuple(cse(t) for t in self.tapes)
        grads: list[tuple[tuple[Tape, dict[str, str]], ...]] = []
        value_mains = blocks.prepare(self.tapes, True, True)[
            0
        ]  # value-only split (choice of the reverse value block)
        for value, body in zip(values, self.tapes):
            name = body.outputs[0][0]
            try:
                names = [name] + [f"tangent{d}_{name}" for d in range(3)]
                tape = cse(keep_outputs(forward(body, point_seeds()), names))
                grads.append(
                    ((tape, dict(zip(names, ["f[0]", "g[0]", "g[1]", "g[2]"]))),)
                )
            except NotImplementedError:
                # f from the reverse tape's forward sweep, or from the value block when that costs less (cost as
                # if only the value blocks were split: the same choice with or without SHARED_SPLIT)
                grads_ = [f"grad_point{a}" for a in range(3)]
                full = reverse(body, name)
                both = cse(keep_outputs(full, [name, *grads_]))
                grad = cse(keep_outputs(full, grads_))
                if tape_cost(both) <= tape_cost(value_mains[len(grads)]) + tape_cost(
                    grad
                ):
                    grads.append(
                        (
                            (
                                both,
                                dict(
                                    zip(
                                        [name, *grads_],
                                        ["f[0]", "g[0]", "g[1]", "g[2]"],
                                    )
                                ),
                            ),
                        )
                    )
                else:
                    grads.append(
                        (
                            (value, {name: "f[0]"}),
                            (grad, {g: f"g[{a}]" for a, g in enumerate(grads_)}),
                        )
                    )
        return values, tuple(grads), tuple(enclosure(t) for t in self.tapes)

    @cached_property
    def _split(
        self,
    ) -> tuple[
        tuple[Tape, ...],
        tuple[tuple[tuple[Tape, dict[str, str]], ...], ...],
        tuple[tuple[Tape, frozenset[str]], ...],
        Split | None,
    ]:
        """(value, value_grad, bound) blocks of _unsplit with their param-only values in one prologue, and the split.

        SHARED_SPLIT: the value, value_grad and bound blocks of all bodies split together
        (passes.split_uniform_blocks); a param-only value that several blocks read runs once per design.
        Else only the value blocks split (value_grad and bound read the params and recompute the rest).
        """
        values, grads, bounds = self._unsplit
        shared, min_cost = self.options
        if not shared:
            split = split_uniform_blocks(
                list(values), min_cost, runtime_cuda.HOIST_MIN_SAVING
            )
            mains = split.mains if split else values
            grads = tuple(
                ((mains[k], g[0][1]), g[1]) if len(g) == 2 else g
                for k, g in enumerate(grads)
            )
            return mains, grads, bounds, split
        # each distinct block once (a reverse-mode value_grad's value block is the value tape), body by body: the
        # ext slots of body k do not move when a later body changes (equal function text: REUSE finds it)
        blocks_in = [
            t
            for k in range(len(values))
            for t in (values[k], grads[k][-1][0], bounds[k][0])
        ]
        split = split_uniform_blocks(blocks_in, min_cost, runtime_cuda.HOIST_MIN_SAVING)
        if split is None:
            return values, grads, bounds, None
        mains, grad_mains, bound_mains = (
            split.mains[0::3],
            split.mains[1::3],
            split.mains[2::3],
        )
        grads = tuple(
            ((mains[k], g[0][1]), (grad_mains[k], g[1][1]))
            if len(g) == 2
            else ((grad_mains[k], g[0][1]),)
            for k, g in enumerate(grads)
        )
        bounds = tuple((t, ops) for t, (_, ops) in zip(bound_mains, bounds))
        return tuple(mains), grads, bounds, split

    @property
    def n_params(self) -> int:
        """Width P of the program's param buffer."""
        return self.tapes[0].n_params

    def ext(self, params: Tensor) -> Tensor:
        """The param rows the device functions read: [B, n_ext] (prologue output) or params itself."""
        split = self.prepared[1]
        if split is None:
            return params.contiguous()
        return runtime_cuda.uniform_params(split, params)

    @cached_property
    def value_tapes(self) -> tuple[Tape, ...]:
        """Per body: output "f"."""
        return tuple(_renamed(t, {t.outputs[0][0]: "f"}) for t in self.prepared[0])

    @property
    def value_grad_parts(self) -> tuple[tuple[tuple[Tape, dict[str, str]], ...], ...]:
        """Per body: code blocks that set f and g[0..2] (see _unsplit, _split)."""
        return self._split[1]

    @property
    def bound_tapes(self) -> tuple[tuple[Tape, frozenset[str]], ...]:
        """Per body: enclosure tape (outputs v, L; bounds.enclosure) and the ops it has no rule for (see _split)."""
        return self._split[2]

    @property
    def unbounded(self) -> tuple[frozenset[str], ...]:
        """Per body: ops without a bound rule (empty: the body is certified on every box)."""
        return tuple(ops for _, ops in self.bound_tapes)

    @cached_property
    def param_vjp_tapes(self) -> tuple[Tape, ...]:
        """Per body: outputs gp{k} = seed * d f / d param k (unsplit body tape; seed in local slot 0)."""
        names = [f"grad_param{k}" for k in range(self.n_params)]
        return tuple(
            _renamed(
                cse(keep_outputs(vjp(t), names)),
                {n: f"gp{k}" for k, n in enumerate(names)},
            )
            for t in self.tapes
        )

    def _body_functions(
        self, kind: str
    ) -> list[tuple[list[tuple[Tape, dict[str, str]]], str | None]]:
        """Per body: (code blocks, seed) of its function of this kind (see _function)."""
        if kind == "value":
            return [([(t, {"f": "f[0]"})], None) for t in self.value_tapes]
        if kind == "value_grad":
            return [
                (
                    list(parts),
                    "(scalar_t)1" if any(_reads_local(t) for t, _ in parts) else None,
                )
                for parts in self.value_grad_parts
            ]
        if kind == "bound":
            return [
                ([(t, {"v": "f[0]", "L": "f[1]"})], "r") for t, _ in self.bound_tapes
            ]
        if kind == "param_vjp":
            targets = {f"gp{j}": f"gp[{j}]" for j in range(self.n_params)}
            return [([(t, targets)], "seed") for t in self.param_vjp_tapes]
        raise ValueError(f"unknown device function kind {kind!r}")

    def device_functions(self, kinds: tuple[str, ...] = ("value", "value_grad")) -> str:
        """CUDA source of the tk_slot_* device functions of these kinds (no prelude, no kernels)."""
        n = len(self.tapes)
        lines = [f"#define TK_P {max(self.n_params, 1)}"]
        tapes = []
        for kind in ("value", "value_grad", "bound", "param_vjp"):
            if kind not in kinds:
                continue
            extra_params, extra_args = _KIND_ARGS[kind]
            for k, (parts, seed) in enumerate(self._body_functions(kind)):
                tapes += [t for t, _ in parts]
                lines += _function(f"tk_{kind}_{k}", parts, extra_params, seed)
            lines += _dispatch(kind, n, extra_params, extra_args)
        return "\n".join(emit_cuda.table_declarations(*tapes) + lines) + "\n"

    def part_sizes(self, kinds: tuple[str, ...]) -> list[int]:
        """Instructions per code block of the relocatable functions of these kinds (to choose max_instrs)."""
        return [
            len(t.instrs)
            for kind in kinds
            for parts, _ in self._body_functions(kind)
            for t, _ in parts
        ]

    def relocatable_functions(
        self, kinds: tuple[str, ...], max_instrs: int | None = None
    ) -> tuple[tuple[DeviceFunction, ...], str]:
        """The body functions of these kinds as separate units, and the tk_slot_* dispatch source that calls them.

        For separate -rdc compiles linked together (octree/cuda/source.py): each function has extern linkage and
        a content-hash name; the dispatch (non-inline tk_slot_<kind>) declares the functions it calls. Same
        code blocks as device_functions, except that a reverse-mode value_grad (value block, then gradient
        block) calls the body's value function and a function of the gradient block only: the value block
        is then compiled once, and the largest function (on the critical path of a parallel compile) is smaller.

        With max_instrs, code blocks longer than that are cut into subtree functions (compiler/subtrees.py).

        Returns:
            (distinct functions, subtree functions included; dispatch source without prelude).
        """
        units: dict[str, DeviceFunction] = {}
        values = (
            [
                _relocatable("value", parts, seed, max_instrs)
                for parts, seed in self._body_functions("value")
            ]
            if "value" in kinds or "value_grad" in kinds
            else []
        )
        dispatch = []
        for kind in kinds:
            extra_params, extra_args = _KIND_ARGS[kind]
            calls = []
            for k, (parts, seed) in enumerate(self._body_functions(kind)):
                if (
                    kind == "value_grad" and len(parts) == 2
                ):  # reverse mode: (value block, gradient block)
                    grad = _relocatable(kind, parts[1:], seed, max_instrs)
                    body = [(values[k], _KIND_ARGS["value"][1]), (grad, extra_args)]
                else:
                    body = [(_relocatable(kind, parts, seed, max_instrs), extra_args)]
                units.update((f.name, f) for f, _ in body)
                units.update((c.name, c) for f, _ in body for c in f.callees)
                calls.append(body)
            dispatch += [
                units[name].declaration
                for name in dict.fromkeys(f.name for c in calls for f, _ in c)
            ]
            dispatch += _relocatable_dispatch(kind, extra_params, calls)
        return tuple(units.values()), "\n".join(dispatch) + "\n"

    def kernels(
        self, dtype: torch.dtype, vjp: bool = False
    ) -> Mapping[str, runtime_cuda.CudaKernel]:
        """The indexed eval kernels (or, with vjp, the param VJP kernels) of this program, compiled once per dtype."""
        kinds, names, code = (
            (("param_vjp",), VJP_KERNELS, _VJP_SOURCE)
            if vjp
            else (("value", "value_grad", "bound"), EVAL_KERNELS, _EVAL_SOURCE)
        )

        def source() -> str:
            return emit_cuda.with_functions(
                emit_cuda.PRELUDE, self.device_functions(kinds) + code
            )

        return runtime_cuda.compile_module(
            ("indexed", vjp, self.tapes, self.options), source, names, dtype
        )


def _reads_local(tape: Tape) -> bool:
    """True if the tape reads local slots (the reverse-mode fallback reads its seed there)."""
    return any(ins.op == "local" for ins in tape.instrs)


def _renamed(tape: Tape, names: dict[str, str]) -> Tape:
    """Tape with its outputs renamed."""
    return Tape(
        tape.instrs, tuple((names.get(n, n), k) for n, k in tape.outputs), tape.n_params
    )


_EVAL_SOURCE = r"""
extern "C" __global__ void idx_value(const scalar_t* points, const int* slot, const int* slot_body,
    const int* slot_design, const scalar_t* params, scalar_t* out, int n, int n_params) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int s = slot[i];
  tk_slot_value(slot_body[s], points[3 * i], points[3 * i + 1], points[3 * i + 2], params, slot_design[s], n_params,
                out + i);
}

extern "C" __global__ void idx_value_grad(const scalar_t* points, const int* slot, const int* slot_body,
    const int* slot_design, const scalar_t* params, scalar_t* out, scalar_t* grad, int n, int n_params) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int s = slot[i];
  tk_slot_value_grad(slot_body[s], points[3 * i], points[3 * i + 1], points[3 * i + 2], params, slot_design[s],
                     n_params, out + i, grad + 3 * i);
}


extern "C" __global__ void idx_bound(const scalar_t* points, const scalar_t* radius, const int* slot,
    const int* slot_body, const int* slot_design, const scalar_t* params, scalar_t* out, int n, int n_params) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int s = slot[i];
  tk_slot_bound(slot_body[s], points[3 * i], points[3 * i + 1], points[3 * i + 2], params, slot_design[s], n_params,
                radius[i], out + 2 * i);
}
"""

_VJP_SOURCE = r"""
// One thread per padded position j; source[j] is a point index or -1 (padding). Each design's points
// start on a warp boundary, so a warp sums one design: partial[warp][k] = sum over its lanes.
extern "C" __global__ void idx_param_vjp(const scalar_t* points, const int* slot, const int* slot_body,
    const int* slot_design, const scalar_t* params, const scalar_t* seed, const int* source, scalar_t* partial,
    int n_padded, int n_params, int p) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j - (int)(threadIdx.x % 32) >= n_padded) return;  // whole warp past the end
  scalar_t gp[TK_P];
  for (int k = 0; k < TK_P; ++k) gp[k] = 0;
  int i = j < n_padded ? source[j] : -1;
  if (i >= 0 && seed[i] != 0) {
    int s = slot[i];
    tk_slot_param_vjp(slot_body[s], points[3 * i], points[3 * i + 1], points[3 * i + 2], params, slot_design[s],
                      n_params, seed[i], gp);
  }
  for (int k = 0; k < p; ++k) {
    scalar_t v = gp[k];
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (threadIdx.x % 32 == 0) partial[(size_t)(j / 32) * p + k] = v;
  }
}

// out[b][k] = sum of the partial rows of design b's warps, in warp order.
extern "C" __global__ void idx_sum_partials(const scalar_t* partial, const int* warp_offsets, scalar_t* out,
    int n_designs, int p) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n_designs * p) return;
  int b = t / p, k = t % p;
  scalar_t acc = 0;
  for (int w = warp_offsets[b]; w < warp_offsets[b + 1]; ++w) acc += partial[(size_t)w * p + k];
  out[t] = acc;
}
"""


class IndexedField:
    """The program's bodies as a slot field (fields.SlotField) for one param buffer.

    Attributes:
        program: Body tapes and sources.
        params: [B, P] param buffer (may require grad; the gradient goes through param_vjp).
        slot_body, slot_design: [S] int64 slot tables (design-major).
    """

    def __init__(
        self,
        program: IndexedProgram,
        params: Tensor,
        slot_body: Tensor,
        slot_design: Tensor,
    ) -> None:
        """
        Args:
            program: From indexed_program().
            params: [B, P] param buffer.
            slot_body: [S] body of each slot.
            slot_design: [S] design of each slot (non-decreasing).
        """
        if params.device.type != "cuda":
            raise ValueError(
                f"IndexedField runs on CUDA only, got {params.device} "
                "(on CPU and MPS use the eager slot field, octree.fields.EagerSlotField)"
            )
        self.program, self.params = program, params
        self.slot_body, self.slot_design = slot_body.long(), slot_design.long()
        self.device = params.device
        self._tables = (slot_body.int().contiguous(), slot_design.int().contiguous())

    @cached_property
    def ext(self) -> Tensor:
        """The param rows the device functions read (program.ext). On first use, so a caller can start the
        compiles of its kernels (octree/cuda/source.py) before the prologue kernel compiles."""
        return self.program.ext(self.params.detach())

    def value(self, points: Tensor, slot: Tensor) -> Tensor:
        """[N] field of slot[i] at points[i]."""
        points, slot = points.contiguous(), slot.int().contiguous()
        out = points.new_empty(points.shape[0])
        runtime_cuda.launch_args(
            self.program.kernels(points.dtype)["idx_value"],
            points.shape[0],
            [
                points,
                slot,
                *self._tables,
                self.ext,
                out,
                points.shape[0],
                self.ext.shape[1],
            ],
        )
        return out

    def value_grad(self, points: Tensor, slot: Tensor) -> tuple[Tensor, Tensor]:
        """([N] value, [N, 3] gradient w.r.t. the point)."""
        points, slot = points.contiguous(), slot.int().contiguous()
        out, grad = (
            points.new_empty(points.shape[0]),
            points.new_empty(points.shape[0], 3),
        )
        runtime_cuda.launch_args(
            self.program.kernels(points.dtype)["idx_value_grad"],
            points.shape[0],
            [
                points,
                slot,
                *self._tables,
                self.ext,
                out,
                grad,
                points.shape[0],
                self.ext.shape[1],
            ],
        )
        return out, grad

    def bound(
        self, points: Tensor, slot: Tensor, radius: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Enclosure on boxes: ([N] v, [N] L) with |field(p) - v| <= L * radius for p within radius of points[i]."""
        points, slot, radius = (
            points.contiguous(),
            slot.int().contiguous(),
            radius.to(points.dtype).contiguous(),
        )
        out = points.new_empty(points.shape[0], 2)
        runtime_cuda.launch_args(
            self.program.kernels(points.dtype)["idx_bound"],
            points.shape[0],
            [
                points,
                radius,
                slot,
                *self._tables,
                self.ext,
                out,
                points.shape[0],
                self.ext.shape[1],
            ],
        )
        return out[:, 0], out[:, 1]

    def param_vjp(self, points: Tensor, slot: Tensor, seed: Tensor) -> Tensor:
        """[B, P] = sum_i seed[i] * d f_slot[i](points[i]) / d params, summed per design in a fixed order."""
        n_designs, p = self.params.shape
        if p == 0:
            return self.params.new_zeros(n_designs, 0)
        source, warp_offsets = padded_by_design(
            self.slot_design[slot.long()], n_designs
        )
        points, slot, seed = (
            points.contiguous(),
            slot.int().contiguous(),
            seed.contiguous().to(points.dtype),
        )
        kernels = self.program.kernels(points.dtype, vjp=True)
        n_padded = source.shape[0]
        partial = points.new_empty(n_padded // WARP, p)
        runtime_cuda.launch_args(
            kernels["idx_param_vjp"],
            n_padded,
            [
                points,
                slot,
                *self._tables,
                self.ext,
                seed,
                source,
                partial,
                n_padded,
                self.ext.shape[1],
                p,
            ],
        )
        out = points.new_empty(n_designs, p)
        runtime_cuda.launch_args(
            kernels["idx_sum_partials"],
            n_designs * p,
            [partial, warp_offsets, out, n_designs, p],
        )
        return out

    def evaluate(self, points: Tensor, slot: Tensor) -> Tensor:
        """[N] field with autograd to points and to self.params."""
        return _IndexedEval.apply(points, self.params, self, slot)


class _IndexedEval(torch.autograd.Function):
    """Value of an IndexedField with gradients to the points and the param buffer."""

    @staticmethod
    def forward(
        ctx, points: Tensor, params: Tensor, field: IndexedField, slot: Tensor
    ) -> Tensor:
        ctx.field, ctx.slot = field, slot
        ctx.save_for_backward(points)
        return field.value(points.detach(), slot)

    @staticmethod
    def backward(ctx, grad: Tensor):
        (points,) = ctx.saved_tensors
        field, slot = ctx.field, ctx.slot
        grad_points = (
            field.value_grad(points.detach(), slot)[1] * grad[:, None]
            if ctx.needs_input_grad[0]
            else None
        )
        grad_params = (
            field.param_vjp(points.detach(), slot, grad)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_points, grad_params, None, None


def padded_by_design(design: Tensor, n_designs: int) -> tuple[Tensor, Tensor]:
    """Order points by design, each design padded to whole warps. No host sync (static sizes).

    Args:
        design: [N] design of each point.
        n_designs: B.

    Returns:
        source: [N_pad] int32 point index per padded position (-1: padding); N_pad = whole warps for N + 31 B.
        warp_offsets: [B + 1] int32 first warp of each design.
    """
    n = design.shape[0]
    n_pad = (n + (WARP - 1) * n_designs + WARP - 1) // WARP * WARP
    order = torch.argsort(design, stable=True)
    counts = torch.bincount(design, minlength=n_designs)
    padded = (counts + WARP - 1) // WARP * WARP
    start, padded_start = (
        torch.cumsum(counts, 0) - counts,
        torch.cumsum(padded, 0) - padded,
    )
    d = design[order]
    position = padded_start[d] + torch.arange(n, device=design.device) - start[d]
    source = torch.full((n_pad,), -1, dtype=torch.int32, device=design.device)
    source[position] = order.int()
    warp_offsets = torch.cat(
        [padded.new_zeros(1), torch.cumsum(padded, 0) // WARP]
    ).int()
    return source, warp_offsets


def design_major_pairs(designs_per_body: Sequence[int]) -> list[tuple[int, int]]:
    """(body, design) of every slot, design-major: body k has designs 0..designs_per_body[k]-1."""
    return [
        (body, design)
        for design in range(max(designs_per_body, default=0))
        for body, n in enumerate(designs_per_body)
        if design < n
    ]


def design_major_slots(
    designs_per_body: Sequence[int], device: torch.device
) -> tuple[Tensor, Tensor]:
    """design_major_pairs as tensors.

    Args:
        designs_per_body: Number of designs of each body (B, or 1 for a body without batch).
        device: Device of the tables.

    Returns:
        ([S] body, [S] design), int64.
    """
    pairs = design_major_pairs(designs_per_body)
    body = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
    design = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
    return body, design


def indexed_program(tape: Tape, body_names: list[str]) -> IndexedProgram:
    """IndexedProgram of these bodies of a program tape (one output per body).

    Args:
        tape: Program tape.
        body_names: Bodies in slot-body order.

    Returns:
        IndexedProgram (cached per tape and names: cutting the body tapes walks the whole tape).
    """
    return _program(tape, tuple(body_names))


@cache
def _program(tape: Tape, body_names: tuple[str, ...]) -> IndexedProgram:
    return IndexedProgram(tuple(keep_outputs(tape, [name]) for name in body_names))
