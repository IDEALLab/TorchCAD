#!/bin/bash
# CUDA parity gate: one GPU job for the current HEAD (a snapshot of the committed tree).
# On success it writes $(git rev-parse --git-common-dir)/gpu-ok/<sha>; scripts/hooks/pre-push and the Claude Code
# hook in .claude/settings.json refuse a push of a SHA without that stamp.
#
# Usage: scripts/gpu_check.sh            (waits for the job; prints the result)
# Env:   TORCHCAD_PYTHON  python to run (default: <repo>/.venv/bin/python, else python3)
#        GPU_CHECK_SBATCH extra sbatch options (default for Euler: -A es_fuge --gpus=rtx_4090:1 --exclude=eu-g6-063)
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
SHA=$(git rev-parse HEAD)
STAMPS="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu-ok"
mkdir -p "$STAMPS"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "gpu_check: uncommitted changes are not checked (the job tests HEAD $SHA)" >&2
fi
if ! command -v sbatch >/dev/null; then echo "gpu_check: no sbatch here (run it on Euler)" >&2; exit 2; fi
COMMON=$(cd "$(git rev-parse --git-common-dir)" && pwd)
PY=${TORCHCAD_PYTHON:-$ROOT/.venv/bin/python}
[ -x "$PY" ] || PY=$COMMON/../.venv/bin/python  # a worktree: the venv of the main checkout
[ -x "$PY" ] || PY=$(command -v python3)
WORK=${SCRATCH:-/tmp}/torchcad-gpu-check/$SHA
rm -rf "$WORK"; mkdir -p "$WORK/tree"
git archive "$SHA" | tar -x -C "$WORK/tree"
cat > "$WORK/job.sh" <<JOB
#!/bin/bash
module load stack/2024-06 gcc/12.2.0 cuda/12.8.0 >/dev/null 2>&1 || true
export PYTHONPATH=$WORK/tree PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TORCHCAD_COMPILER_CACHE=\$(mktemp -d)
cd $WORK/tree
set -e
# examples: compiled with no eager fallback, fields and grads = eager (CUDA)
$PY -m pytest -q -p no:cacheprovider --compiler-strict tests/compiler/test_examples_parity.py -k cuda
# templates = fused = eager, first and second order (double backward through templates and loops)
$PY -m pytest -q -p no:cacheprovider tests/compiler/test_templates.py -k "match_fused or double_backward"
# incremental trace checked against fresh traces
$PY -m pytest -q -p no:cacheprovider --incr-verify tests/compiler/test_incremental.py
# octree: CUDA pipeline and hybrid vs the torch reference (low resolution)
if [ -f tests/mesh/test_octree_cuda.py ]; then
  $PY -m pytest -q -p no:cacheprovider tests/mesh/test_octree_cuda.py tests/mesh/test_octree_hybrid.py -k "matches_reference"
fi
JOB
chmod +x "$WORK/job.sh"
echo "gpu_check: HEAD $SHA, job log $WORK/job.log"
OPTS=${GPU_CHECK_SBATCH:--A es_fuge --gpus=rtx_4090:1 --exclude=eu-g6-063}
# shellcheck disable=SC2086
if sbatch --wait $OPTS -c 8 --mem-per-cpu=4G --time=00:30:00 -J gpu_check -o "$WORK/job.log" "$WORK/job.sh"; then
  date -Iseconds > "$STAMPS/$SHA"
  tail -n 3 "$WORK/job.log"; echo "gpu_check: OK, stamp $STAMPS/$SHA"
else
  tail -n 30 "$WORK/job.log"; echo "gpu_check: FAILED for $SHA" >&2; exit 1
fi
