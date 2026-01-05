#!/bin/bash
# Exit 0 if every SHA given has a gpu_check stamp (scripts/gpu_check.sh), else print why and exit 1.
# Off Euler (no sbatch) it only warns and exits 0.
STAMPS="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu-ok"
missing=()
for sha in "$@"; do [ -f "$STAMPS/$sha" ] || missing+=("$sha"); done
[ ${#missing[@]} -eq 0 ] && exit 0
msg="no CUDA parity stamp for ${missing[*]}: run scripts/gpu_check.sh on Euler first (git push --no-verify skips the check)"
if ! command -v sbatch >/dev/null; then echo "warning: $msg" >&2; exit 0; fi
echo "error: $msg" >&2
exit 1
