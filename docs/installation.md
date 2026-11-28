# Installation

CERM targets Python 3.10–3.13. The PyPI distribution name is `CERM`; the
Python import name is `cerm`.

## Install from PyPI

CERM is distributed as an alpha release. To include pre-releases:

```bash
python -m pip install --pre CERM
```

To reproduce the initial public release, use `python -m pip install CERM==1.0.0a1`.
The current source checkout is 1.0.1a1. Source versions and documentation
may describe changes not yet published to PyPI; install the corresponding
source revision to use them.

Verify the environment with:

```bash
python -m pip check
python -c "import cerm; print(cerm.__version__)"
```

## Install from a source checkout

When testing unreleased changes, install the desired repository revision directly:

```bash
python -m pip install -e .
```

Then follow [Getting started](getting_started.md).

## Development installation

```bash
python -m pip install -e ".[test]"
python -m pytest
```

For lint, build, and distribution checks:

```bash
python -m pip install -e ".[dev]"
```

For the documentation site:

```bash
python -m pip install -e ".[docs]"
python -m mkdocs build --strict
```

Research-only dependencies, OpenML audit runners, and cross-library benchmark
workflows are maintained in a separate research workspace rather than as an
installation extra of the CERM package. Those artifacts will be published
separately.

## Install a locally built wheel

Build a wheel with:

```bash
python -m pip install build
python -m build
```

Then install the generated wheel from `dist/`:

```bash
python -m pip install dist/cerm-*.whl
```

The ordinary Python estimator path does not require a compiler. Native
prediction compilation requires a compatible local C++ compiler; optional
training kernels may use a compatible prebuilt library or a locally compiled
library when available. Semantic and optimized Python
prediction backends remain available without a compiler.

## Supported input scope

The current package supports dense NumPy arrays and pandas DataFrames. Sparse
matrices, GPU training, and out-of-core training are outside the supported
scope. See [limitations](limitations.md) before deployment evaluation.
