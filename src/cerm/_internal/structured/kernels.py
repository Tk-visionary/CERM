"""Lazy optional native kernels, built from bundled source.

The pure NumPy/SciPy paths require no compiler. No import-time build,
network access, or writes to the installed package. This module contains
only process-local state and is not part of a fitted estimator.
"""
from functools import lru_cache
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

_lock = threading.RLock()


@lru_cache(maxsize=None)
def _load(source):
    cpp = source.endswith(".cpp")
    cc = shutil.which("c++" if cpp else "cc")
    if cc is None or os.name != "posix":
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="cerm-structured-") as tmp:
            target = Path(tmp) / "kernel.so"
            subprocess.run(
                [cc, *(["-std=c++17"] if cpp else []), *(["-march=native"] if source in ("curvature207.cpp","neighbors208.cpp") else []), "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                 str(Path(__file__).with_name(source)), "-o", str(target), "-lm"],
                check=True, capture_output=True, timeout=30,
            )
            return ctypes.CDLL(str(target))
    except (OSError, subprocess.SubprocessError):
        return None


def native_function(source, name, argtypes, restype=None):
    if os.environ.get("CERM_PERTURBATION_PYTHON") == "1":
        return None
    with _lock:
        lib = _load(source)
        if lib is None:
            return None
        f = getattr(lib, name)
        f.argtypes = argtypes
        f.restype = restype
        return f
