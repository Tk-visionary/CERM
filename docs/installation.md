# Installation

CERM supports Python 3.10--3.13. Install a released package with:

```bash
python -m pip install CERM
```

The current documentation describes the development source; the last
published wheel may still use the historical defaults. To use the new API:


```bash
git clone https://github.com/Tk-visionary/CERM.git
cd CERM
python -m pip install -e .
```

Required numerical libraries are declared in pyproject.toml. The optional
structured C kernels are compiled lazily from bundled source on supported
systems, with NumPy/SciPy fallbacks when compilation is unavailable.
Set CERM_PERTURBATION_PYTHON=1 to force the reference kernels. No extra
machine-learning package is needed. Portable deployment needs only the numerical runtime dependencies;
see [API reference](api_reference.md#portable-inference).

See [development](development.md) for reproducible CI environments.
