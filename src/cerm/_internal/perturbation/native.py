"""Optional private C kernels. Import never starts a compiler.

Compile packaged sources in a private temporary directory on first use.
Failure (including no compiler) selects a NumPy/SciPy implementation.
No downloaded code or prebuilt binaries, no writes into the package.
"""
from functools import lru_cache
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

import numpy as np
from scipy import sparse

_lock = threading.RLock()


@lru_cache(maxsize=None)
def _load(source):
    compiler = shutil.which("cc")
    if compiler is None or os.name != "posix":
        return None
    path = Path(__file__).with_name(source)
    try:
        with tempfile.TemporaryDirectory(prefix="cerm-perturbation-") as temp:
            target = Path(temp) / "kernel.so"
            subprocess.run(
                [compiler, "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                 str(path), "-o", str(target)],
                check=True, capture_output=True, timeout=30,
            )
            return ctypes.CDLL(str(target))
    except (OSError, subprocess.SubprocessError):
        return None


def _csr(n, p, ptr, ix, v):
    return sparse.csr_matrix((v, ix, ptr), shape=(n, p))


def _gram(n, p, ptr, ix, v, out):
    A = _csr(n, p, ptr, ix, v)
    out[:] = (A.T @ A).toarray()


def _cross(n, q, ap, ai, av, bp, bi, bv, out):
    A = _csr(n, out.shape[0], ap, ai, av)
    B = _csr(n, q, bp, bi, bv)
    out[:] = (A.T @ B).toarray()


def _hist(n, d, B, m, ids, bins, z, r, H):
    Z = z[ids]
    e = r[ids]
    V = np.column_stack((np.ones(m), e, Z, Z * Z, Z * e[:, None]))
    for j in range(d):
        np.add.at(H[j], bins[ids, j], V)


def _batch(n, d, m, I, pairs, r, r2, out):
    from . import reference_screen as ref

    for j, (a, b) in enumerate(pairs):
        h, g, s = ref.moments(I.T, r, (a,) if b < 0 else (a, b))
        best = -np.inf
        for lev in range(4):
            best = max(best, ref.cell_score(h, g, s) / n)
            if lev < 3:
                h, g, s = ref.reduce(h), ref.reduce(g), ref.reduce(s)
        out[j] = best


def _packed_matrix(n, p, s, ix, v):
    return _csr(n, p, np.arange(n + 1) * s, ix.ravel(), v.ravel())


def _packed_moments(n, p, s, R, q, ix, v, region, z, y, H, h, B, D, g):
    A = _packed_matrix(n, p, s, ix, v)
    H[:] = (A.T @ A).toarray()
    h[:] = A.T @ y
    for r in range(R):
        a = region == r
        u = z[a]
        B[r] = A[a].T @ u
        D[r] = u.T @ u
        g[r] = u.T @ y[a]


def _packed_predict(n, s, q, ix, v, region, z, c, b, out):
    out[:] = np.sum(v * c[ix], axis=1)
    a = region >= 0
    if q and np.any(a):
        out[a] += np.sum(z[a] * b[region[a]], axis=1)


def _route(n, d, x, axis, cut, left, right, leaf, out):
    ids = np.zeros(n, dtype=np.int32)
    active = axis[ids] >= 0
    while np.any(active):
        j = ids[active]
        ids[active] = np.where(
            x[active, axis[j]] * 16 < cut[j], left[j], right[j]
        )
        active = axis[ids] >= 0
    out[:] = leaf[ids]


def _groups(n, R, ids, ptr, order):
    a = np.flatnonzero(ids >= 0)
    order[:len(a)] = a[np.argsort(ids[a], kind="stable")]
    ptr[1:] = np.cumsum(np.bincount(ids[a], minlength=R))


def _means(n, d, q, R, ids, axes, X, mu, cnt):
    for r in range(R):
        a = np.flatnonzero(ids == r)
        cnt[r] = len(a)
        for j in range(1, q):
            k = axes[r, j]
            if k >= 0 and len(a):
                mu[r, j] = np.mean(2 * X[a, k] - 1)


def _basis(n, d, q, ids, axes, X, mu, z):
    for r in range(len(axes)):
        a = np.flatnonzero(ids == r)
        z[a, 0] = 1
        for j in range(1, q):
            k = axes[r, j]
            if k >= 0:
                z[a, j] = 2 * X[a, k] - 1 - mu[r, j]


def _local_cross(n, s, q, rows, ix, v, z, B):
    A = _packed_matrix(len(ix), B.shape[0], s, ix, v)
    B[:] = A[rows].T @ z


_fallbacks = {
    "moments.c": {"gram": _gram, "cross": _cross},
    "region_hist.c": {"hist": _hist},
    "screen.c": {"batch": _batch},
    "packed.c": {"moments": _packed_moments, "predict": _packed_predict},
    "route.c": {"route": _route, "groups": _groups},
    "local_region.c": {"means": _means, "basis": _basis},
    "local_cross.c": {"cross": _local_cross},
}


class _Function:
    def __init__(self, source, name):
        self.source = source
        self.name = name
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        # Explicit fallback enables testing the no-compiler path.
        if os.environ.get("CERM_PERTURBATION_PYTHON") != "1":
            with _lock:
                lib = _load(self.source)
                if lib is not None:
                    fn = getattr(lib, self.name)
                    fn.argtypes = self.argtypes
                    fn.restype = self.restype
            if lib is not None:
                return fn(*args)
        return _fallbacks[self.source][self.name](*args)


class Library:
    def __init__(self, source):
        self.source = source
        self.functions = {}

    def __getattr__(self, name):
        if name not in _fallbacks[self.source]:
            raise AttributeError(name)
        if name not in self.functions:
            self.functions[name] = _Function(self.source, name)
        return self.functions[name]
