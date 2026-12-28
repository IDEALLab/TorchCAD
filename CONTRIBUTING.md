# Contributing

Bug reports, questions and pull requests are welcome on [GitHub](https://github.com/IDEALLab/TorchCAD/issues).
For a bug, please include the YAML program or a short script that shows it.

## Setup

TorchCAD needs Python 3.11 or newer.

```bash
git clone https://github.com/IDEALLab/TorchCAD.git
cd TorchCAD
python -m venv .venv
source .venv/bin/activate
pip install -e ".[all,dev]"
```

`dev` installs the test and documentation tools. `all` installs every optional feature.

## Tests

```bash
pytest -m "not slow"        # what CI runs
pytest                      # everything
pytest -m cuda              # only the tests that need a CUDA GPU
```

CUDA tests are skipped on a machine without a GPU, and CI has none. If you change `torchcad/compiler/` or
`torchcad/octree/`, please run them on a GPU and say so in the pull request.

CI runs the compiler tests with two extra checks:

```bash
pytest -m "not slow" tests/compiler --incr-verify --compiler-strict
```

## Lint and format

CI uses a fixed version of [ruff](https://docs.astral.sh/ruff/).

```bash
pip install ruff==0.17.6
ruff check
ruff format
```

## Documentation

```bash
zensical build --clean --config-file docs/zensical.toml
```

## Commits and pull requests

- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/), for example
  `fix(loader): reject unknown keys`.
- Keep a pull request to one topic, and add tests for new behavior.

To add a primitive or an operation, follow the steps in [AGENTS.md](AGENTS.md). It also lists the coding style and the
batching rules.

## License

TorchCAD is distributed under the LGPL-3.0-or-later and also offered under a commercial license, see
[LICENSE](LICENSE). Please contact the maintainers before you start on a large contribution.

ETH Zurich needs your permission to offer your contribution under both licenses. Before we merge your first pull
request, please sign the [contributor agreement](https://torchcad.ideal.ethz.ch/cla/). You sign once.
