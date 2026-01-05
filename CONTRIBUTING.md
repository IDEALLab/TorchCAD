# Contributing

## CUDA parity gate (compiler and octree mesher)

CI runs on CPU only, so CUDA kernels are checked before a push with one GPU job on Euler:

```bash
scripts/gpu_check.sh          # tests HEAD (committed tree); on success writes .git/gpu-ok/<sha>
```

It runs, in a few minutes: the examples parity test on CUDA with `--compiler-strict` (no eager fallback, fields and
gradients equal eager), templates = fused = eager for first and second order, `--incr-verify` on the incremental
trace tests, and the octree CUDA pipeline and hybrid pipeline against the torch reference.

Install the pre-push hook once per clone (worktrees share it):

```bash
ln -sf ../../scripts/hooks/pre-push "$(git rev-parse --git-common-dir)/hooks/pre-push"
```

`git push` then refuses commits without a stamp and prints the command to run; `git push --no-verify` skips the
check. Off Euler (no `sbatch`) the hook only warns. Claude Code runs the same check before `git push` and
`gh pr merge` (`.claude/settings.json`, `scripts/hooks/claude_pre_push.sh`).
