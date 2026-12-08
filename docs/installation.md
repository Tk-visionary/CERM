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


## Optional fused C++ acceleration

Stage206 includes an experimental fused C++17 training backend for the
structured squared-regression and binary-classification hot paths.
Opt in with the environment variable:

```bash
CERM_FUSED_CPP=1 python train.py
```

A C++17 compiler named c++ is required on a supported POSIX system.
The source is bundled in the pure Python wheel, compiled lazily in a
temporary directory once per process, and loaded using ctypes. No
network access or changes to the installed package are needed.
Compilation failure or unavailable compiler falls back to the
established implementation. CERM_PERTURBATION_PYTHON=1 disables
both the C and C++ optional kernels. The default does not compile the
new C++ source; repeated fits can amortize its cold compilation cost.
Portable inference does not depend on these kernels.
