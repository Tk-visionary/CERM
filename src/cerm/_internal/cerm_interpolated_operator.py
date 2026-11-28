"""Bounded-workspace operators on local spline supports."""

from __future__ import annotations

from itertools import combinations
import numpy as np
from scipy import sparse, linalg
from scipy.sparse.linalg import LinearOperator, lsqr, cg
from .cerm_interpolated_krylov import shared_shifted_krylov


class PackedSplineBasis:
    """Pack each univariate CSR row into at most degree+1 active slots."""

    def __init__(self, parts, slots=None):
        if not parts:
            raise ValueError("at least one feature basis is required")
        parts = [sparse.csr_matrix(p, dtype=np.float64, copy=True) for p in parts]
        n, d = parts[0].shape[0], len(parts)
        for p in parts:
            p.sum_duplicates()
            p.eliminate_zeros()
            p.sort_indices()
            if p.shape[0] != n or not np.isfinite(p.data).all():
                raise ValueError("incompatible spline basis")
        count = max(int(np.diff(p.indptr).max(initial=0)) for p in parts)
        slots = max(1, count) if slots is None else int(slots)
        if slots < max(1, count):
            raise ValueError("packed support capacity exceeded")
        self.indices = np.full((n,d,slots), -1, dtype=np.int32)
        self.values = np.zeros((n,d,slots), dtype=np.float64)
        self.cards = np.array([p.shape[1] for p in parts], dtype=np.int32)
        for j,p in enumerate(parts):
            counts = np.diff(p.indptr)
            rows = np.repeat(np.arange(n),counts)
            position = np.arange(p.nnz) - np.repeat(p.indptr[:-1],counts)
            self.indices[rows,j,position] = p.indices
            self.values[rows,j,position] = p.data


def native_kernel_orders(left, right, order, threads=1, *, checked=False, simd=True):
    from .cerm_training_core_runtime import TrainingCoreUnavailable, load_native_training_core

    # Both train and validation splines have the same support bound, but
    # observed maximum occupancy can differ (e.g. extrapolation).
    slots = max(1, max(int(np.diff(p.indptr).max(initial=0))
                       for p in (*left,*right)))
    a = PackedSplineBasis(left, slots)
    b = a if left is right else PackedSplineBasis(right, slots)
    try:
        return load_native_training_core().interpolated_kernel(a,b,order,threads,checked=checked,simd=simd)
    except (TrainingCoreUnavailable, OSError):
        return None


class TensorTableOperator(LinearOperator):
    """Implicit feature-table matvec/adjoint with local support products.

    Native mode stores only packed univariate basis rows. Python fallback
    materializes one small row-chunk/table at a time. The full tensor design,
    training Gram and normal matrix are never stored by this operator.
    """

    def __init__(self, parts, order, native=True, chunk_rows=256):
        self.parts = tuple(sparse.csr_matrix(p, dtype=np.float64) for p in parts)
        if not self.parts or not 1 <= order <= min(3,len(parts)) or chunk_rows < 1:
            raise ValueError("invalid tensor table layout")
        self.order = order
        self.chunk_rows = int(chunk_rows)
        cards = [p.shape[1] for p in parts]
        self.combinations = tuple(js for k in range(1,order+1)
                                  for js in combinations(range(len(parts)),k))
        offsets = [0]
        for js in self.combinations:
            offsets.append(offsets[-1] + int(np.prod([cards[j] for j in js],dtype=np.int64)))
        if offsets[-1] > np.iinfo(np.int32).max:
            raise ValueError("tensor table exceeds int32 budget")
        self.offsets = np.asarray(offsets,dtype=np.int32)
        self.blocks = np.full((len(self.combinations),3),-1,dtype=np.int32)
        for i,js in enumerate(self.combinations):
            self.blocks[i,:len(js)] = js
        self.packed = None
        self.core = None
        if native:
            from .cerm_training_core_runtime import TrainingCoreUnavailable, load_native_training_core
            try:
                core = load_native_training_core()
                if core._interpolated_table_mv is not None:
                    self.packed = PackedSplineBasis(self.parts)
                    self.core = core
            except (TrainingCoreUnavailable, OSError):
                pass
        super().__init__(dtype=np.dtype("float64"),shape=(self.parts[0].shape[0],offsets[-1]))

    @property
    def backend(self):
        return "native" if self.core is not None else "chunked"

    def _apply(self, vector, transpose):
        from .cerm_interpolated_regression import _row_tensor
        vector = np.asarray(vector,dtype=np.float64).reshape(-1)
        if vector.size != self.shape[int(not transpose)]:
            raise ValueError("tensor table operator vector mismatch")
        if self.core is not None:
            return self.core.interpolated_table_mv(
                self.packed,self.blocks,self.offsets,vector,transpose)
        out = np.zeros(self.shape[int(transpose)],dtype=np.float64)
        for start in range(0,self.shape[0],self.chunk_rows):
            stop = min(start+self.chunk_rows,self.shape[0])
            parts = [p[start:stop] for p in self.parts]
            for j,js in enumerate(self.combinations):
                block = parts[js[0]]
                for f in js[1:]:
                    block = _row_tensor(block,parts[f])
                weight = 1. if len(js)<3 else .5
                a,b = self.offsets[j:j+2]
                if transpose:
                    out[a:b] += weight*np.asarray(block.T @ vector[start:stop]).ravel()
                else:
                    out[start:stop] += weight*np.asarray(block @ vector[a:b]).ravel()
        return out

    def normal_matvec(self, vector):
        """Uncentered A.T A product, fused in native implementations."""
        if self.core is not None and self.core._interpolated_table_normal is not None:
            return self.core.interpolated_table_normal(
                self.packed,self.blocks,self.offsets,vector)
        return self.rmatvec(self.matvec(vector))

    def gram_diagonal(self):
        """Exact table-column squared norms without forming table rows."""
        squared = [part.multiply(part) for part in self.parts]
        squared_op = TensorTableOperator(squared,self.order,
                                        native=self.core is not None,
                                        chunk_rows=self.chunk_rows)
        diagonal = squared_op.rmatvec(np.ones(self.shape[0]))
        # Squared triple weights are 1/4 rather than 1/2.
        for j,js in enumerate(self.combinations):
            if len(js)==3:
                a,b = self.offsets[j:j+2]
                diagonal[a:b] *= .5
        return diagonal

    def _matvec(self, x):
        return self._apply(x,False)

    def _rmatvec(self, x):
        return self._apply(x,True)


def matrix_free_ridge_path(operator, y, alphas, max_steps=48, *, screen=None):
    """Shared Krylov path; preconditioned CG and LSQR safety fallbacks.

    Cap the stored Krylov basis to 32 MiB. LSQR uses an implicit centered
    design, not a dense normal matrix. Stop based on the actual normal
    residual, with a bounded explicit failure instead of silently accepting
    nonfinite or poorly converged parameters.
    """
    n,p = operator.shape
    y = np.asarray(y,dtype=np.float64)
    mean = operator.rmatvec(np.full(n,1./n))
    ymean = float(y.mean())
    yc = y-ymean

    def mv(w):
        z = operator.matvec(w)
        return z-z.mean()

    def rmv(v):
        return operator.rmatvec(v-v.mean())

    centered = LinearOperator((n,p),matvec=mv,rmatvec=rmv,dtype=np.float64)
    rhs = rmv(yc)

    def normal(w):
        return operator.normal_matvec(w)-n*mean*(mean@w)

    alphas = tuple(float(a) for a in alphas)
    budget = min(max_steps,max(1,(32*1024**2)//(8*max(1,p))))
    try:
        sols,residuals,steps = shared_shifted_krylov(normal,rhs,alphas,budget,rtol=1e-7)
    except (linalg.LinAlgError, ValueError):
        sols = [None]*len(alphas)
        residuals = [np.inf]*len(alphas)
        steps = 0
    tolerance = 1e-7*max(1.,np.linalg.norm(rhs))
    diagonal = None
    for alpha,coef,residual in zip(alphas,sols,residuals):
        # An optional selection-side callback may reject an approximate
        # coefficient only by an independent objective certificate.
        # It cannot affect the solve of any other shift.
        if (screen is not None and coef is not None and np.isfinite(coef).all()
                and screen(alpha,coef)):
            yield None,None,{"solver":"certified_screened","krylov_steps":steps,
                            "normal_residual":float(residual)}
            continue
        backend = "shared_krylov"
        if coef is not None:
            residual = np.linalg.norm(rmv(mv(coef))+alpha*coef-rhs)
        if coef is None or not np.isfinite(coef).all() or not np.isfinite(residual) or residual > tolerance:
            if diagonal is None:
                diagonal = np.maximum(operator.gram_diagonal()-n*mean**2,0.)
            shifted = LinearOperator((p,p),matvec=lambda w:normal(w)+alpha*w,
                                     dtype=np.float64)
            preconditioner = LinearOperator((p,p),matvec=lambda w:w/(diagonal+alpha),
                                            dtype=np.float64)
            kwargs = dict(x0=coef,M=preconditioner,maxiter=1500,atol=0.)
            try:
                coef,info = cg(shifted,rhs,rtol=1e-9,**kwargs)
            except TypeError:  # SciPy 1.10/1.11 use tol rather than rtol.
                coef,info = cg(shifted,rhs,tol=1e-9,**kwargs)
            residual = np.linalg.norm(rmv(mv(coef))+alpha*coef-rhs)
            backend = "preconditioned_cg"
            if info<0 or not np.isfinite(coef).all() or not np.isfinite(residual) or residual>tolerance:
                result = lsqr(centered,yc,damp=np.sqrt(alpha),atol=1e-10,btol=1e-10,
                              iter_lim=3000)
                coef = result[0]
                residual = np.linalg.norm(rmv(mv(coef))+alpha*coef-rhs)
                backend = "lsqr"
                if (not np.isfinite(coef).all() or not np.isfinite(residual)
                        or residual>1e-5*max(1.,np.linalg.norm(rhs))):
                    raise linalg.LinAlgError("matrix-free ridge failed normal residual check")
        yield coef,ymean-float(mean@coef),{"solver":backend,"krylov_steps":steps,
                                          "normal_residual":float(residual)}
