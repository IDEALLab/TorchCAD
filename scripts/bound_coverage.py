"""Coverage of the Lipschitz / interval rules over all example programs: which tape ops each node type and body
needs that have no rule, today (compiler/bounds/builder.py) and after the planned rules.

Usage (GPU job):
    python scripts/bound_coverage.py > coverage.txt
Per body: ops without a rule in its tape (re-rolled, as the field kernels run it). Per node type: ops without a
rule among the instructions the node owns (taps.NodeProgram, not re-rolled: solver steps appear unrolled, an
iterate macro of the re-rolled tape is reported per body).
"""

import traceback
from collections import Counter, defaultdict
from pathlib import Path

import torch

import torchcad.extralib  # noqa: F401  (registers the extralib shape loaders)
from torchcad.compiler import dispatch
from torchcad.compiler.bounds.builder import MONOTONE, RULES, _base_op
from torchcad.compiler.ir import keep_outputs
from torchcad.compiler.program import node_program
from torchcad.loader import SHAPE_LOADERS
from torchcad.program import CADProgram

ROOT = Path(__file__).parents[1]
INPUTS = {"point", "param", "const", "local"}
# Rules the bound module will add (plan): elementwise ops, products, loop over items.
PLANNED = {
    "tan",
    "lgamma",
    "pow",
    "pow_scalar",
    "clamp_tensor",
    "dot",
    "cross",
    "softmax",
    "loop",
    "winner",
    "table_at",
    "reciprocal",
    "atan2",
    "logsumexp",
    "norm",
}


def family(op: str) -> str:
    """Op family: dot3 / dot4 -> dot, softmax8 -> softmax, logsumexp5 -> logsumexp, norm2 -> norm."""
    base = _base_op(op)
    for prefix in ("dot", "softmax", "logsumexp", "norm"):
        if base.startswith(prefix):
            return prefix
    return base


def missing(ops: Counter, planned: bool) -> dict[str, int]:
    """Ops with no rule (today, or after the planned rules)."""
    out = {}
    for op, n in ops.items():
        if op in INPUTS or op in RULES or _base_op(op) in MONOTONE:
            continue
        if planned and family(op) in PLANNED:
            continue
        out[op] = n
    return out


def main() -> None:
    yamls = sorted(
        set((ROOT / "examples").rglob("*.yaml"))
        | set((ROOT / "tests/programs").rglob("*.yaml"))
        | set((ROOT / "tests/compiler/fixtures").rglob("*.yaml"))
    )
    by_type: dict[str, dict] = defaultdict(
        lambda: {"nodes": 0, "today": Counter(), "after": Counter(), "files": set()}
    )
    body_rows, failed = [], []
    for path in yamls:
        rel = path.relative_to(ROOT)
        try:
            prog = CADProgram.load_from_yaml(path, device="cuda")
            entry = dispatch._entry(prog, torch.device("cuda"), torch.float32)
            if entry.field is None:
                failed.append((rel, entry.reason))
                continue
            tape = entry.field.compiled.lowered.tape
            nodes = node_program(prog, "cuda", torch.float32)
            for name, _ in tape.outputs:
                ops = Counter(i.op for i in keep_outputs(tape, [name]).instrs)
                kinds = sorted(
                    {
                        n.kind or "<unnamed>"
                        for p, n in nodes.table.nodes.items()
                        if p.split("/")[0] == name
                    }
                )
                body_rows.append(
                    (rel, name, missing(ops, False), missing(ops, True), kinds)
                )
            instrs = nodes.full.lowered.tape.instrs
            for info in nodes.table.nodes.values():
                kind = info.kind or "<unnamed>"
                ops = Counter(instrs[k].op for k in info.own_instrs)
                row = by_type[kind]
                row["nodes"] += 1
                row["today"].update(missing(ops, False))
                row["after"].update(missing(ops, True))
                row["files"].add(str(rel))
        except Exception as e:
            failed.append((rel, f"{type(e).__name__}: {str(e)[:120]}"))
            traceback.print_exc(limit=1)
    print("\n## Node types (ops without a rule among the instructions the node owns)")
    print(f"{'type':28s} {'nodes':>5s}  {'today':60s}  after plan")
    for kind in sorted(by_type):
        row = by_type[kind]
        print(
            f"{kind:28s} {row['nodes']:5d}  {str(dict(row['today']))[:60]:60s}  {dict(row['after'])}"
        )
    unseen = sorted(set(SHAPE_LOADERS) - set(by_type))
    print(
        f"\nRegistered shape types not used by any example program ({len(unseen)}): {unseen}"
    )
    print("\n## Bodies with ops left after the planned rules")
    for rel, name, today, after, kinds in body_rows:
        if after:
            print(f"{rel!s:60s} {name:24s} after plan: {after}   node types: {kinds}")
    clean = sum(1 for _, _, today, _, _ in body_rows if not today)
    clean_after = sum(1 for _, _, _, after, _ in body_rows if not after)
    left = Counter(k for _, _, _, after, kinds in body_rows if after for k in kinds)
    print(
        f"\nNode types in bodies with ops left after the plan (count of such bodies): {dict(left.most_common())}"
    )
    print(
        f"\n{len(body_rows)} bodies: {clean} fully covered today, {clean_after} after the planned rules"
    )
    print(f"\n## Programs not compiled ({len(failed)})")
    for rel, reason in failed:
        print(f"  {rel}: {reason}")


if __name__ == "__main__":
    main()
