"""Experimental smooth interpolation of finite-state tensor tables.

This research estimator is deliberately separate from the fused public IR.
It supports finite numeric dense arrays only. Model selection uses a split
of the training data; no external test labels are used.
"""
from itertools import combinations
import numpy as np
from scipy import sparse, linalg
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import SplineTransformer

from .cerm_interpolated_krylov import (
    shared_shifted_krylov, shared_inverse_shifted_path, dual_rmse_interval, validation_row_rms,
)
from .cerm_interpolated_certificate import CertificateUnavailable, CertifiedRidgeBounds, CertifiedGramBounds
from .cerm_interpolated_adaptive import adaptive_matrix_free_scores, adaptive_matrix_free_refit
from .cerm_interpolated_operator import (
    TensorTableOperator, native_kernel_orders, matrix_free_ridge_path,
)


def _row_tensor(left, right):
    """Row-wise sparse tensor product with one direct CSR construction."""
    left, right = left.tocsr(), right.tocsr()
    n = left.shape[0]
    na, nb = np.diff(left.indptr).astype(np.int64), np.diff(right.indptr).astype(np.int64)
    counts = na * nb
    indptr = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    rows = np.repeat(np.arange(n), counts)
    positions = np.arange(indptr[-1]) - np.repeat(indptr[:-1], counts)
    a = left.indptr[rows] + positions // nb[rows]
    b = right.indptr[rows] + positions % nb[rows]
    indices = left.indices[a].astype(np.int64) * right.shape[1] + right.indices[b]
    result = sparse.csr_matrix((left.data[a] * right.data[b], indices, indptr),
                               shape=(n, left.shape[1] * right.shape[1]))
    result.eliminate_zeros()
    return result


_DENSE_SYSTEM_LIMIT = 2000
_ALPHAS = (.001, .01, .1, 1.0)


def _apply_reflectors(storage, tau, vector, reverse=False):
    """Apply LAPACK lower-storage Householder Q or Q.T without forming Q."""
    out = np.array(vector, dtype=np.float64, copy=True)
    indices = range(len(tau)-1, -1, -1) if reverse else range(len(tau))
    for i in indices:
        tail = storage[i+2:, i]
        block = out[i+1:]
        product = tau[i] * (block[0] + tail @ block[1:])
        block[0] -= product
        block[1:] -= tail * product
    return out


def _tridiagonal_path(gram, rhs, alphas):
    """One symmetric reduction, then O(n) shifted band solves.

    Applying the stored Householder reflectors to the right-hand side and
    each solution avoids materializing eigenvectors or the orthogonal matrix.
    """
    storage, diagonal, off_diagonal, tau, info = linalg.lapack.dsytrd(
        np.array(gram, order="F", copy=True), lower=1, overwrite_a=1
    )
    if info != 0:
        raise linalg.LinAlgError("symmetric tridiagonal reduction failed")
    transformed = _apply_reflectors(storage, tau, rhs)
    band = np.empty((2, len(diagonal)), dtype=np.float64)
    band[1, :-1] = off_diagonal
    band[1, -1] = 0.
    results = []
    for alpha in alphas:
        band[0] = diagonal + alpha
        reduced = linalg.solveh_banded(band, transformed, lower=True, check_finite=False)
        solution = _apply_reflectors(storage, tau, reduced, reverse=True)
        residual = gram @ solution + alpha * solution - rhs
        if (not np.isfinite(solution).all() or
                np.linalg.norm(residual) > 1e-8 * max(1., np.linalg.norm(rhs))):
            raise linalg.LinAlgError("shifted ridge residual too large")
        results.append(solution)
    return results


def _positive_definite_path(gram, rhs, alphas, *, cholesky_only=False):
    """Solve a ridge path without a full eigendecomposition when possible.

    The shifted tridiagonal or Cholesky solve is checked against the
    regularized system. A spectral fallback handles numerical factorization
    failure rather than silently accepting nonfinite coefficients.
    """
    gram = np.asarray(gram, dtype=np.float64)
    rhs = np.asarray(rhs, dtype=np.float64)
    n = len(gram)
    alphas = tuple(float(alpha) for alpha in alphas)
    if any(not np.isfinite(alpha) or alpha <= 0 for alpha in alphas):
        raise ValueError("ridge alpha must be finite and positive")
    # For longer paths, a single symmetric reduction is cheaper than repeated
    # dense factorizations on this backend. Fall back if its residual fails.
    if not cholesky_only and n >= 384 and len(alphas) >= 3:
        try:
            results = _tridiagonal_path(gram, rhs, alphas)
        except linalg.LinAlgError:
            pass
        else:
            yield from results
            return
    for alpha in alphas:
        system = np.array(gram, order="F", copy=True)
        system.flat[::n+1] += alpha
        try:
            factor = linalg.cho_factor(system, lower=True, overwrite_a=True,
                                       check_finite=False)
            solution = linalg.cho_solve(factor, rhs, check_finite=False)
            residual = gram @ solution + alpha * solution - rhs
            # Backward-error check relative to the actual right-hand side;
            # very ill-conditioned cases take the conservative fallback.
            if (not np.isfinite(solution).all() or
                    np.linalg.norm(residual) > 1e-8 * max(1., np.linalg.norm(rhs))):
                raise linalg.LinAlgError("ridge residual too large")
        except linalg.LinAlgError:
            eigenvalues, vectors = linalg.eigh(gram, check_finite=False, driver="evd")
            solution = vectors @ ((vectors.T @ rhs) / (np.maximum(eigenvalues, 0.) + alpha))
            residual = gram @ solution + alpha * solution - rhs
            if (not np.isfinite(solution).all() or
                    np.linalg.norm(residual) > 1e-7 * max(1., np.linalg.norm(rhs))):
                raise linalg.LinAlgError("ridge solve failed residual check")
        yield solution


def _center_train_kernel(K):
    means = K.mean(axis=0)
    return K - means[:, None] - means[None, :] + means.mean(), means


def _center_cross_kernel(K, train_means):
    return K - K.mean(axis=1, keepdims=True) - train_means[None, :] + train_means.mean()


def _owned_centered_gram(A,mean,block_bytes=1024**2):
    """Build one owned Fortran-order Gram in bounded column panels."""
    n,p = A.shape
    G = np.empty((p,p),dtype=np.float64,order="F")
    width = max(1,min(p,block_bytes//(8*max(1,p))))
    columns = A.tocsc()
    transpose = columns.T.tocsr()
    for start in range(0,p,width):
        stop = min(start+width,p)
        panel = (transpose@columns[:,start:stop]).toarray()
        correction = np.outer(mean,mean[start:stop])
        correction *= n
        panel -= correction
        G[:,start:stop] = panel
    return G


def _owned_primal_path(A,yc,mean,alphas):
    """Consume a single Gram; check solves using original sparse products.

    LAPACK may allocate its own workspace. We do not keep a second dense
    reference Gram while reducing or factoring the owned matrix.
    """
    if not alphas or any(not np.isfinite(a) or a<=0. for a in alphas):
        raise ValueError("ridge alpha must be finite and positive")
    rhs = np.asarray(A.T@yc).ravel()
    G = _owned_centered_gram(A,mean)
    p = len(rhs)
    if len(alphas)==1:
        G.flat[::p+1] += alphas[0]
        factor = linalg.cho_factor(G,lower=True,overwrite_a=True,check_finite=False)
        results = [linalg.cho_solve(factor,rhs,check_finite=False)]
    else:
        lwork,info = linalg.lapack.dsytrd_lwork(p,lower=1)
        if info!=0 or not np.isfinite(lwork):
            raise linalg.LinAlgError("tridiagonal workspace query failed")
        storage,diagonal,off,tau,info = linalg.lapack.dsytrd(
            G,lower=1,overwrite_a=1,lwork=max(p,int(lwork)))
        if info!=0:
            raise linalg.LinAlgError("owned tridiagonal reduction failed")
        transformed = _apply_reflectors(storage,tau,rhs)
        band = np.zeros((2,p),dtype=np.float64)
        band[1,:-1] = off
        results = []
        for alpha in alphas:
            band[0] = diagonal+alpha
            z = linalg.solveh_banded(band,transformed,lower=True,check_finite=False)
            results.append(_apply_reflectors(storage,tau,z,reverse=True))
    tolerance = 1e-8*max(1.,np.linalg.norm(rhs))
    if not np.isfinite(tolerance):
        raise linalg.LinAlgError("owned primal rhs norm overflow")
    for alpha,coef in zip(alphas,results):
        e = np.asarray(A@coef).ravel()-mean@coef-yc
        residual = np.asarray(A.T@e).ravel()-mean*e.sum()+alpha*coef
        if (not np.isfinite(coef).all() or not np.isfinite(residual).all()
                or np.linalg.norm(residual)>tolerance):
            raise linalg.LinAlgError("owned primal solve failed normal residual check")
    return results


def _ridge_path(A, y, alphas, *, cholesky_only=False, owned_gram=False):
    """Exact centered ridge in the smaller bounded dense coordinate space."""
    n, p = A.shape
    ymean = float(np.mean(y))
    yc = y - ymean
    if p <= n and p <= _DENSE_SYSTEM_LIMIT:
        mean = np.asarray(A.mean(axis=0)).ravel()
        if owned_gram and p>=384:
            try:
                solutions = _owned_primal_path(A,yc,mean,tuple(alphas))
            except (linalg.LinAlgError,ValueError,FloatingPointError):
                pass
            else:
                for coef in solutions:
                    yield coef,ymean-float(mean@coef)
                return
        gram = (A.T @ A).toarray() - n * np.outer(mean, mean)
        rhs = np.asarray(A.T @ yc).ravel()
        for coef in _positive_definite_path(gram, rhs, alphas, cholesky_only=cholesky_only):
            yield coef, ymean - float(mean @ coef)
    elif n <= _DENSE_SYSTEM_LIMIT:
        K, means = _center_train_kernel((A @ A.T).toarray())
        for dual in _positive_definite_path(K, yc, alphas, cholesky_only=cholesky_only):
            dual -= dual.mean()
            coef = np.asarray(A.T @ dual).ravel()
            yield coef, ymean - float(means @ dual)
    else:
        # Retain the original bounded-memory sparse fallback for large systems.
        for alpha in alphas:
            model = Ridge(alpha=alpha, solver="lsqr", tol=1e-5, max_iter=1500).fit(A, y)
            yield model.coef_, float(model.intercept_)


def _kernel_orders(left, right, max_order):
    """Compute cumulative table Grams through elementary symmetric products.

    If g_j is the Gram of feature j, the order-k interaction Gram is the
    elementary symmetric polynomial e_k(g_1,...,g_d), scaled by 1/(k-1)^2
    for k >= 2. The recurrence visits each feature once, without materializing
    its pair or triple tensor features. Matrices are bounded by the caller's
    training-row budget.
    """
    shape = (left[0].shape[0], right[0].shape[0])
    accum = [np.zeros(shape, dtype=np.float64) for _ in range(max_order)]
    for i, (a, b) in enumerate(zip(left, right)):
        g = a.toarray() @ b.toarray().T
        for k in range(min(i+1, max_order)-1, 0, -1):
            accum[k] += accum[k-1] * g
        accum[0] += g
    cumulative = accum[0]
    yield cumulative
    for k in range(1, max_order):
        cumulative = cumulative + accum[k] / (k*k)
        yield cumulative


def _table_widths(parts, max_order):
    widths = [part.shape[1] for part in parts]
    total = 0
    for order in range(1, max_order+1):
        total += sum(int(np.prod([widths[j] for j in js], dtype=np.int64))
                     for js in combinations(range(len(parts)), order))
        yield total


def _design_orders(parts, max_order):
    """Reuse all lower-order table blocks for each subsequent candidate."""
    blocks = list(parts)
    pairs = {}
    yield sparse.hstack(blocks, format="csr")
    for order in range(2, max_order+1):
        for indices in combinations(range(len(parts)), order):
            if order == 2:
                block = _row_tensor(parts[indices[0]], parts[indices[1]])
                if max_order > 2:
                    pairs[indices] = block
            else:
                block = _row_tensor(pairs[indices[:2]], parts[indices[2]])
            blocks.append(block / (order - 1))
        yield sparse.hstack(blocks, format="csr")


def _kernel_ridge_predictions(K, cross, y, alphas, *, cholesky_only=False):
    centered, means = _center_train_kernel(K)
    centered_cross = _center_cross_kernel(cross, means)
    ymean = float(np.mean(y))
    for dual in _positive_definite_path(centered, y - ymean, alphas, cholesky_only=cholesky_only):
        # Enforce the intercept constraint explicitly.
        dual -= dual.mean()
        yield ymean + centered_cross @ dual


def _kernel_diagonal_orders(parts, max_order):
    accum = [np.zeros(parts[0].shape[0],dtype=np.float64) for _ in range(max_order)]
    for i,part in enumerate(parts):
        g = np.asarray(part.multiply(part).sum(axis=1)).ravel()
        for k in range(min(i+1,max_order)-1,0,-1):
            accum[k] += accum[k-1]*g
        accum[0] += g
    cumulative = accum[0]
    yield cumulative
    for k in range(1,max_order):
        cumulative = cumulative + accum[k]/(k*k)
        yield cumulative


def _primal_rmse_upper(A,B,y,coef,alpha,score):
    """Conservative real-arithmetic upper bound for a primal incumbent."""
    mean = np.asarray(A.mean(axis=0)).ravel()
    ymean = float(np.mean(y))
    centered_prediction = A@coef - mean@coef
    residual = np.asarray(A.T@(centered_prediction-(y-ymean))).ravel() + alpha*coef
    norm_sq = np.asarray(B.multiply(B).sum(axis=1)).ravel() - 2*(B@mean) + mean@mean
    row_rms = np.sqrt(np.mean(np.maximum(norm_sq,0.)))
    # Guard rounding, including the sparse Gram and intercept reductions.
    guard = 128*np.finfo(float).eps*max(A.shape)*max(1.,np.linalg.norm(coef))*max(1.,np.linalg.norm(y))
    radius = (row_rms+guard)*(np.linalg.norm(residual)+guard)/alpha + guard
    return float(np.nextafter(score+radius,np.inf)) if np.isfinite(radius) else np.inf


def _screened_kernel_scores(K,cross,valid_diag,y,y_valid,alphas,incumbent,stats,max_steps,inverse=False):
    """Shared shifted iterates plus strict residual-bounded RMSE screening.

    Every unresolved candidate receives a direct solve, including any
    candidate whose approximate upper endpoint establishes the incumbent.
    """
    centered, means = _center_train_kernel(K)
    centered_cross = _center_cross_kernel(cross,means)
    ymean = float(y.mean())
    rhs = y-ymean
    row_rms = validation_row_rms(valid_diag,cross,K)
    guard = 64*np.finfo(float).eps*(len(K)+512)*max(1.,np.max(np.abs(K)),np.max(np.abs(cross)))
    try:
        if inverse:
            approx,residuals,steps = shared_inverse_shifted_path(
                centered,rhs,alphas,max_steps=max_steps)
        else:
            approx,residuals,steps = shared_shifted_krylov(
                lambda x:centered@x,rhs,alphas,max_steps=max_steps)
        stats["krylov_iterations"] += steps
        stats["shared_paths"] += 1
        intervals = [
            dual_rmse_interval(centered,centered_cross,rhs,solution-solution.mean(),
                               alpha,y_valid,ymean,row_rms,guard)
            for alpha,solution in zip(alphas,approx)
        ]
        best_upper = min([incumbent]+[entry[1] for entry in intervals])
        survivors = [alpha for alpha,entry in zip(alphas,intervals)
                     if not entry[0] > best_upper]
        stats["screened"] += len(alphas)-len(survivors)
        stats["intervals"] += len(alphas)
        stats["max_krylov_residual"] = max(stats["max_krylov_residual"],
                                          float(np.max(residuals)))
    except (linalg.LinAlgError, ValueError):
        survivors = list(alphas)
        stats["krylov_fallbacks"] += 1
    for alpha,solution in zip(survivors,_positive_definite_path(centered,rhs,survivors)):
        solution -= solution.mean()
        _,upper,score = dual_rmse_interval(
            centered,centered_cross,rhs,solution,alpha,y_valid,ymean,row_rms,guard)
        if not np.isfinite(score):
            raise linalg.LinAlgError("nonfinite direct validation score")
        stats["direct_solves"] += 1
        yield alpha,score,upper



def _make_certificate(left,right,order,y,y_valid,stats,**operators):
    try:
        return CertifiedRidgeBounds(left,right,order,y,y_valid,**operators)
    except (CertificateUnavailable,FloatingPointError):
        stats["certificate_unavailable"] += 1
        return None


def _certified_interval(cert,kind,vector,alpha,stats):
    if cert is None:
        return 0.,np.inf
    try:
        bounds = getattr(cert,kind)(vector,alpha)
    except (CertificateUnavailable,FloatingPointError):
        stats["certificate_unavailable"] += 1
        return 0.,np.inf
    stats["certified_intervals"] += 1
    return bounds


def _certified_cholesky_proposal(centered,rhs,alpha,cert,stats):
    """Use the independent objective certificate instead of a duplicate
    BLAS residual test when the proposal is already accurately enclosed.

    Any unsupported or loose certificate, failed factorization, or nonfinite
    proposal takes the ordinary guarded direct path.
    """
    n = len(rhs)
    system = np.array(centered,order="F",copy=True)
    system.flat[::n+1] += alpha
    try:
        factor = linalg.cho_factor(system,lower=True,overwrite_a=True,check_finite=False)
        solution = linalg.cho_solve(factor,rhs,check_finite=False)
        if not np.isfinite(solution).all():
            raise linalg.LinAlgError("nonfinite proposal")
        solution -= solution.mean()
        bound = _certified_interval(cert,"dual",solution,alpha,stats)
        if np.isfinite(bound[1]) and bound[1]-bound[0] <= 1e-3*max(1.,bound[1]):
            stats["duplicate_residual_checks_avoided"] += 1
            return solution,bound
    except (linalg.LinAlgError,FloatingPointError):
        pass
    stats["proposal_refinements"] += 1
    solution = next(_positive_definite_path(centered,rhs,(alpha,)))
    solution -= solution.mean()
    return solution,_certified_interval(cert,"dual",solution,alpha,stats)


def _verified_kernel_scores(K,cross,y,y_valid,alphas,incumbent,stats,
                            max_steps,cert,bounds,*,direct_proposals=False):
    """Only outward certified intervals authorize pruning.

    The numerical solver, Gram construction and BLAS are not part of the
    certificate: exact represented table residuals are independently enclosed.
    """
    centered,means = _center_train_kernel(K)
    centered_cross = _center_cross_kernel(cross,means)
    ymean = float(y.mean())
    rhs = y-ymean
    proposals = {}
    if cert is not None and direct_proposals:
        for alpha in alphas:
            proposals[alpha],bounds[alpha] = _certified_cholesky_proposal(
                centered,rhs,alpha,cert,stats)
        stats["proposal_solves"] += len(proposals)
    elif cert is not None:
        try:
            approx,residuals,steps = shared_inverse_shifted_path(
                centered,rhs,alphas,max_steps=max_steps)
            stats["krylov_iterations"] += steps
            stats["shared_paths"] += 1
            stats["max_krylov_residual"] = max(stats["max_krylov_residual"],
                                              float(np.max(residuals)))
            for alpha,solution in zip(alphas,approx):
                bounds[alpha] = _certified_interval(
                    cert,"dual",solution-solution.mean(),alpha,stats)
        except (linalg.LinAlgError,ValueError,FloatingPointError):
            stats["krylov_fallbacks"] += 1
    for alpha in alphas:
        bounds.setdefault(alpha,(0.,np.inf))
    best_upper = min([incumbent]+[entry[1] for entry in bounds.values()])
    survivors = [alpha for alpha in alphas if not bounds[alpha][0]>best_upper]
    stats["intervals"] += len(alphas)
    stats["screened"] += len(alphas)-len(survivors)
    excluded = len(alphas)-len(survivors)
    stats["certified_pruned"] += excluded if not proposals else 0
    stats["certified_excluded_after_solve"] += excluded if proposals else 0
    # Direct solves determine the survivor scores, just as in full search.
    # The certificate itself is independent of the direct solver.
    solved = ((alpha,proposals[alpha]) for alpha in survivors) if proposals else zip(
        survivors,_positive_definite_path(centered,rhs,survivors))
    for alpha,solution in solved:
        if not proposals:
            solution -= solution.mean()
        prediction = ymean+centered_cross@solution
        score = float(np.sqrt(np.mean((prediction-y_valid)**2)))
        if not np.isfinite(score):
            raise linalg.LinAlgError("nonfinite direct validation score")
        interval = bounds[alpha] if proposals else _certified_interval(cert,"dual",solution,alpha,stats)
        # Both enclosures refer to the same exact objective. Retain the
        # tighter intersection when they agree. A contradiction is an
        # implementation/environment failure, never grounds for pruning.
        previous = bounds[alpha]
        intersection = max(previous[0],interval[0]),min(previous[1],interval[1])
        if intersection[0]>intersection[1]:
            raise CertificateUnavailable("inconsistent score enclosures")
        bounds[alpha] = intersection
        stats["direct_solves"] += int(not proposals)
        yield alpha,score,intersection[1]


class InterpolatedStateDesign:
    def __init__(self, knots, degree, order):
        self.knots, self.degree, self.order = knots, degree, order

    def fit(self, X):
        self.splines_ = []
        for column in X.T:
            edges = np.unique(np.quantile(column, np.linspace(0, 1, self.knots)))
            if len(edges) < 2:
                self.splines_.append(None)
            else:
                spline = SplineTransformer(
                    knots=edges[:, None], degree=self.degree, include_bias=True,
                    extrapolation="constant", sparse_output=True,
                )
                self.splines_.append(spline.fit(column[:, None]))
        return self

    def feature_parts(self, X):
        return [
            sparse.csr_matrix(np.ones((len(X), 1))) if spline is None
            else sparse.csr_matrix(spline.transform(X[:, j:j+1]))
            for j, spline in enumerate(self.splines_)
        ]

    def transform(self, X):
        # Only the requested design, not all lower-order concatenations.
        parts = self.feature_parts(X)
        blocks = list(parts)
        pairs = {}
        for order in range(2, self.order+1):
            for indices in combinations(range(len(parts)), order):
                if order == 2:
                    block = _row_tensor(parts[indices[0]], parts[indices[1]])
                    if self.order > 2:
                        pairs[indices] = block
                else:
                    block = _row_tensor(pairs[indices[:2]], parts[indices[2]])
                blocks.append(block / (order - 1))
        return sparse.hstack(blocks, format="csr")


class InterpolatedStateRegressor(RegressorMixin, BaseEstimator):
    """Training-only selection of smooth finite-state tables (numeric pilot)."""

    def __init__(self, random_state=17, max_order=3, solver="direct",
                 kernel_backend="numpy", large_solver="lsqr", krylov_steps=48,
                 native_threads=1):
        self.random_state = random_state
        self.max_order = max_order
        self.solver = solver
        self.kernel_backend = kernel_backend
        self.large_solver = large_solver
        self.krylov_steps = krylov_steps
        self.native_threads = native_threads

    @staticmethod
    def _input(X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] < 1 or not np.isfinite(X).all():
            raise ValueError("interpolated state pilot requires finite numeric matrix")
        return X

    def fit(self, X, y):
        X = self._input(X)
        y = np.asarray(y, dtype=np.float64)
        if y.shape != (len(X),) or not np.isfinite(y).all() or len(X) < 20:
            raise ValueError("interpolated state pilot requires at least 20 finite targets")
        if X.shape[1] > 12:
            raise ValueError("interpolated state pilot is limited to 12 features")
        if self.max_order not in (1, 2, 3):
            raise ValueError("max_order must be 1, 2, or 3")
        if self.solver not in ("direct","cholesky","krylov","inverse_krylov","certified","certified_fast","certified_fast_krylov"):
            raise ValueError("unknown interpolated solver")
        if self.kernel_backend not in ("numpy","native"):
            raise ValueError("kernel_backend must be numpy or native")
        if self.large_solver not in ("lsqr","matrix_free","adaptive_matrix_free"):
            raise ValueError("unknown large_solver")
        adaptive_large = self.large_solver=="adaptive_matrix_free"
        if adaptive_large and self.solver not in ("certified","certified_fast","certified_fast_krylov"):
            raise ValueError("adaptive_matrix_free requires a certified solver")
        if (not isinstance(self.krylov_steps,(int,np.integer)) or
                not 1 <= self.krylov_steps <= 256 or
                not isinstance(self.native_threads,(int,np.integer)) or
                not 1 <= self.native_threads <= 16):
            raise ValueError("invalid Krylov or native thread budget")
        train, valid = train_test_split(np.arange(len(X)), test_size=.25,
                                        random_state=self.random_state + 97)
        rows = []
        # Fixed search space, shared across datasets. Triple tables limited
        # to low dimensions and small knot counts to bound model size.
        max_order = min(self.max_order, 3 if X.shape[1] <= 6 else 2, X.shape[1])
        y_train, y_valid = y[train], y[valid]
        n = len(train)
        self.selection_solver_counts_ = {"primal": 0, "kernel": 0, "sparse": 0,
                                         "matrix_free": 0}
        self.screening_diagnostics_ = {
            "screened":0,"intervals":0,"shared_paths":0,"krylov_iterations":0,
            "direct_solves":0,"krylov_fallbacks":0,"max_krylov_residual":0.,
            "certified_intervals":0,"certificate_unavailable":0,"certified_pruned":0,
            "winner_certified":False,"fast_gram_certificates":0,"proposal_solves":0,
            "certified_excluded_after_solve":0,"duplicate_residual_checks_avoided":0,
            "proposal_refinements":0,"fallback_full_grid":False,
            "matrix_free_certified_intervals":0,"matrix_free_certified_pruned":0,
            "adaptive_groups":0,"adaptive_refinement_steps":0,"adaptive_fallbacks":0,
            "adaptive_pruned_before_fallback":0,
        }
        self.certificate_bounds_ = {}
        self.refit_certificate_ = None
        self.adaptive_attempt_ = None
        fast_certified = self.solver in ("certified_fast","certified_fast_krylov")
        cholesky_only = self.solver=="cholesky" or fast_certified
        certified = self.solver in ("certified","certified_fast","certified_fast_krylov")
        self.matrix_free_diagnostics_ = []
        self.kernel_backend_counts_ = {"native":0,"numpy":0}
        incumbent_upper = np.inf
        grid = {
            (knots, degree): tuple(range(1, min(max_order, 2 if knots > 9 else 3)+1))
            for knots in (5, 9, 17) for degree in (1, 3)
        }

        for (knots, degree), orders in grid.items():
            last_order = max(orders)
            design = InterpolatedStateDesign(knots, degree, last_order).fit(X[train])
            left = design.feature_parts(X[train])
            right = design.feature_parts(X[valid])
            widths = list(_table_widths(left, last_order))
            if n <= _DENSE_SYSTEM_LIMIT:
                primal_orders = sum(width <= n for width in widths)
            elif self.large_solver in ("matrix_free","adaptive_matrix_free"):
                primal_orders = sum(width <= _DENSE_SYSTEM_LIMIT for width in widths)
            else:
                primal_orders = last_order
            A_iter = _design_orders(left, primal_orders)
            B_iter = _design_orders(right, primal_orders)
            for order in range(1, primal_orders+1):
                A, B = next(A_iter), next(B_iter)
                if order not in orders:
                    continue
                key = "primal" if A.shape[1] <= min(n, _DENSE_SYSTEM_LIMIT) else "sparse"
                self.selection_solver_counts_[key] += 1
                cert = (_make_certificate(left,right,order,y_train,y_valid,self.screening_diagnostics_)
                        if certified else None)
                for alpha, (coef, intercept) in zip(
                    _ALPHAS, _ridge_path(A,y_train,_ALPHAS,cholesky_only=cholesky_only,
                                        owned_gram=adaptive_large)
                ):
                    rmse = float(np.sqrt(np.mean((B @ coef + intercept - y_valid)**2)))
                    rows.append((rmse, A.shape[1], knots, degree, order, alpha))
                    if certified:
                        bound = _certified_interval(cert,"primal",coef,alpha,self.screening_diagnostics_)
                        self.certificate_bounds_[knots,degree,order,alpha] = bound
                        incumbent_upper = min(incumbent_upper,bound[1])
                    elif self.solver in ("krylov","inverse_krylov") and key=="primal":
                        incumbent_upper = min(incumbent_upper,_primal_rmse_upper(
                            A,B,y_train,coef,alpha,rmse))
            # Drop materialized primal candidates before dense kernel work.
            del A_iter, B_iter
            if primal_orders:
                del A, B
            if primal_orders < last_order and n > _DENSE_SYSTEM_LIMIT:
                for order in range(primal_orders+1,last_order+1):
                    Aop = TensorTableOperator(left,order,native=self.kernel_backend=="native")
                    Bop = TensorTableOperator(right,order,native=self.kernel_backend=="native")
                    self.selection_solver_counts_["matrix_free"] += 1
                    # Reuse native packed bases when available. With a
                    # Python solve backend the verifier may still use native.
                    cert = (_make_certificate(left,right,order,y_train,y_valid,
                        self.screening_diagnostics_,
                        train_operator=Aop if Aop.core is not None else None,
                        valid_operator=Bop if Bop.core is not None else None)
                        if certified else None)
                    if adaptive_large:
                        self.screening_diagnostics_["adaptive_groups"] += 1
                        try:
                            results = list(adaptive_matrix_free_scores(
                                Aop,Bop,y_train,y_valid,_ALPHAS,cert,incumbent_upper,
                                steps=self.krylov_steps,seed=self.random_state,
                                threads=self.native_threads))
                        except CertificateUnavailable:
                            # Contradictory intervals are not trusted, even
                            # if earlier candidates had separated. Discard
                            # the entire attempted selection and refit.
                            return self._adaptive_full_fallback(X,y)
                        for alpha,score,bound,diagnostic in results:
                            self.matrix_free_diagnostics_.append({**diagnostic,"backend":Aop.backend})
                            stats = self.screening_diagnostics_
                            stats["adaptive_refinement_steps"] += diagnostic["refinement_steps"]
                            stats["adaptive_fallbacks"] += int(diagnostic["fallback"])
                            stats["certified_intervals"] += diagnostic["certificates"]
                            stats["matrix_free_certified_intervals"] += diagnostic["certificates"]
                            stats["certificate_unavailable"] += diagnostic["unavailable"]
                            stats["intervals"] += 1
                            self.certificate_bounds_[knots,degree,order,alpha] = bound
                            incumbent_upper = min(incumbent_upper,bound[1])
                            if score is None:
                                stats["screened"] += 1
                                stats["certified_pruned"] += 1
                                stats["matrix_free_certified_pruned"] += 1
                                stats["adaptive_pruned_before_fallback"] += int(not diagnostic["fallback"])
                            else:
                                rows.append((score,widths[order-1],knots,degree,order,alpha))
                        continue
                    proposals = {}

                    def matrix_screen(alpha,coef):
                        before = self.screening_diagnostics_["certified_intervals"]
                        bound = _certified_interval(cert,"primal",coef,alpha,
                                                    self.screening_diagnostics_)
                        self.screening_diagnostics_["matrix_free_certified_intervals"] += (
                            self.screening_diagnostics_["certified_intervals"]-before)
                        proposals[alpha] = bound
                        # Use only a valid previously completed candidate.
                        # No numerical proxy or validation subset can prune.
                        return bound[0]>incumbent_upper

                    for alpha,(coef,intercept,diagnostic) in zip(
                        _ALPHAS,matrix_free_ridge_path(
                            Aop,y_train,_ALPHAS,self.krylov_steps,
                            screen=matrix_screen if cert is not None else None)
                    ):
                        self.matrix_free_diagnostics_.append({**diagnostic,"backend":Aop.backend})
                        candidate = (knots,degree,order,alpha)
                        if coef is None:
                            self.certificate_bounds_[candidate] = proposals[alpha]
                            self.screening_diagnostics_["screened"] += 1
                            self.screening_diagnostics_["certified_pruned"] += 1
                            self.screening_diagnostics_["matrix_free_certified_pruned"] += 1
                            self.screening_diagnostics_["intervals"] += 1
                            continue
                        rmse = float(np.sqrt(np.mean((Bop@coef+intercept-y_valid)**2)))
                        if not np.isfinite(rmse):
                            raise linalg.LinAlgError("nonfinite matrix-free validation score")
                        rows.append((rmse,widths[order-1],knots,degree,order,alpha))
                        if certified:
                            before = self.screening_diagnostics_["certified_intervals"]
                            bound = _certified_interval(cert,"primal",coef,alpha,
                                                        self.screening_diagnostics_)
                            self.screening_diagnostics_["matrix_free_certified_intervals"] += (
                                self.screening_diagnostics_["certified_intervals"]-before)
                            previous = proposals.get(alpha,(0.,np.inf))
                            bound = max(bound[0],previous[0]),min(bound[1],previous[1])
                            if bound[0]>bound[1]:
                                raise CertificateUnavailable("inconsistent matrix-free score enclosures")
                            self.certificate_bounds_[candidate] = bound
                            incumbent_upper = min(incumbent_upper,bound[1])
                            self.screening_diagnostics_["intervals"] += 1
            elif primal_orders < last_order:
                train_kernels = valid_kernels = None
                checked_gram = False
                if self.kernel_backend == "native":
                    if fast_certified:
                        train_kernels = native_kernel_orders(left,left,last_order,self.native_threads,checked=True)
                        valid_kernels = native_kernel_orders(right,left,last_order,self.native_threads,checked=True)
                        checked_gram = train_kernels is not None and valid_kernels is not None
                    if not checked_gram:
                        train_kernels = native_kernel_orders(left,left,last_order,self.native_threads)
                        valid_kernels = native_kernel_orders(right,left,last_order,self.native_threads)
                if train_kernels is None or valid_kernels is None:
                    train_kernels = _kernel_orders(left,left,last_order)
                    valid_kernels = _kernel_orders(right,left,last_order)
                    self.kernel_backend_counts_["numpy"] += 1
                else:
                    self.kernel_backend_counts_["native"] += 1
                diagonal = _kernel_diagonal_orders(right,last_order)
                for order,(K,cross,valid_diag) in enumerate(zip(train_kernels,valid_kernels,diagonal),1):
                    if order <= primal_orders:
                        continue
                    self.selection_solver_counts_["kernel"] += 1
                    if certified:
                        cert = None
                        if checked_gram:
                            try:
                                cert = CertifiedGramBounds(left,right,order,y_train,y_valid,K,cross)
                            except (CertificateUnavailable,FloatingPointError):
                                pass
                            else:
                                self.screening_diagnostics_["fast_gram_certificates"] += 1
                        if cert is None:
                            cert = _make_certificate(left,right,order,y_train,y_valid,self.screening_diagnostics_)
                        bounds = {}
                        for alpha,rmse,upper in _verified_kernel_scores(
                            K,cross,y_train,y_valid,_ALPHAS,incumbent_upper,
                            self.screening_diagnostics_,self.krylov_steps,cert,bounds,
                            direct_proposals=self.solver=="certified_fast"
                        ):
                            rows.append((rmse,widths[order-1],knots,degree,order,alpha))
                            incumbent_upper = min(incumbent_upper,upper)
                        for alpha,bound in bounds.items():
                            self.certificate_bounds_[knots,degree,order,alpha] = bound
                    elif self.solver in ("krylov","inverse_krylov"):
                        for alpha,rmse,upper in _screened_kernel_scores(
                            K,cross,valid_diag,y_train,y_valid,_ALPHAS,incumbent_upper,
                            self.screening_diagnostics_,self.krylov_steps,
                            inverse=self.solver=="inverse_krylov"
                        ):
                            rows.append((rmse,widths[order-1],knots,degree,order,alpha))
                            incumbent_upper = min(incumbent_upper,upper)
                    else:
                        for alpha,prediction in zip(_ALPHAS,_kernel_ridge_predictions(
                            K,cross,y_train,_ALPHAS,cholesky_only=cholesky_only
                        )):
                            rmse = float(np.sqrt(np.mean((prediction-y_valid)**2)))
                            rows.append((rmse,widths[order-1],knots,degree,order,alpha))
                del train_kernels,valid_kernels,K,cross
        self.selection_evaluations_ = len(rows)
        self.full_search_evaluations_ = sum(map(len, grid.values())) * len(_ALPHAS)
        best = min(rows)
        if adaptive_large and self.screening_diagnostics_["adaptive_groups"]:
            best = min(rows,key=lambda row:(self.certificate_bounds_.get(
                row[2:],(0.,np.inf))[1],row))
        _, _, knots, degree, order, alpha = best
        self.selection_ = best
        if certified:
            winner = (knots,degree,order,alpha)
            upper = self.certificate_bounds_.get(winner,(0.,np.inf))[1]
            other_lower = min((bound[0] for key,bound in self.certificate_bounds_.items()
                               if key!=winner),default=np.inf)
            self.screening_diagnostics_["winner_certified"] = bool(
                len(self.certificate_bounds_)==self.full_search_evaluations_
                and np.isfinite(upper) and upper<other_lower)
            self.screening_diagnostics_["winner_interval"] = self.certificate_bounds_.get(winner,(0.,np.inf))
            self.screening_diagnostics_["other_lower_bound"] = other_lower
            if (adaptive_large and self.screening_diagnostics_["adaptive_groups"]
                    and not self.screening_diagnostics_["winner_certified"]):
                return self._adaptive_full_fallback(X,y)
            if (fast_certified and not self.screening_diagnostics_["winner_certified"]
                    and self.screening_diagnostics_["duplicate_residual_checks_avoided"]):
                # If the exact winner is not separated, unchecked proposals
                # must not decide a numerical tie. Re-run the guarded full
                # grid and retain the attempted certificate diagnostics.
                diagnostics = self.screening_diagnostics_
                bounds = self.certificate_bounds_
                reference = InterpolatedStateRegressor(
                    random_state=self.random_state,max_order=self.max_order,
                    solver="direct",kernel_backend=self.kernel_backend,
                    large_solver="matrix_free" if adaptive_large else self.large_solver,
                    krylov_steps=self.krylov_steps,
                    native_threads=self.native_threads).fit(X,y)
                diagnostics["fallback_full_grid"] = True
                for name,value in vars(reference).items():
                    if name.endswith("_"):
                        setattr(self,name,value)
                self.screening_diagnostics_ = diagnostics
                self.certificate_bounds_ = bounds
                key = self.selection_[2:]
                diagnostics["winner_interval"] = bounds.get(key,(0.,np.inf))
                diagnostics["other_lower_bound"] = min(
                    (b[0] for k,b in bounds.items() if k!=key),default=np.inf)
                return self
        self.selection_rows_ = rows
        self.n_features_in_ = X.shape[1]
        self.design_ = InterpolatedStateDesign(knots, degree, order).fit(X)
        parts = self.design_.feature_parts(X)
        width = list(_table_widths(parts,order))[-1]
        self.matrix_free_refit_ = (self.large_solver in ("matrix_free","adaptive_matrix_free") and
                                   min(len(X),width)>_DENSE_SYSTEM_LIMIT)

        if self.matrix_free_refit_:
            op = TensorTableOperator(parts,order,native=self.kernel_backend=="native")
            if adaptive_large:
                self.coef_,self.intercept_,diagnostic = adaptive_matrix_free_refit(
                    op,y,alpha,steps=self.krylov_steps,seed=self.random_state,
                    threads=self.native_threads)
            else:
                self.coef_,self.intercept_,diagnostic = next(
                    matrix_free_ridge_path(op,y,(alpha,),self.krylov_steps))
            self.matrix_free_diagnostics_.append({**diagnostic,"backend":op.backend,"refit":True})
            if certified:
                # Reuse the local-table proof with a one-row dummy validation
                # view; refit_error uses only the full training table.
                cert = _make_certificate(parts,[part[:1] for part in parts],order,
                                         y,y[:1],self.screening_diagnostics_,
                                         train_operator=op if op.core is not None else None)
                if cert is not None:
                    try:
                        self.refit_certificate_ = cert.refit_error(self.coef_,self.intercept_,alpha)
                    except (CertificateUnavailable,FloatingPointError):
                        self.screening_diagnostics_["certificate_unavailable"] += 1
        else:
            # The fast certified paths already have the univariate basis
            # and coordinate layout. Refit dual coefficients through the
            # implicit adjoint rather than constructing the final CSR.
            if len(X)<width and len(X)<=_DENSE_SYSTEM_LIMIT:
                kernels = None
                if self.kernel_backend == "native":
                    if fast_certified:
                        kernels = native_kernel_orders(parts,parts,order,self.native_threads,checked=True)
                    if kernels is None:
                        kernels = native_kernel_orders(parts,parts,order,self.native_threads)
                if kernels is None:
                    for K in _kernel_orders(parts,parts,order):
                        pass
                else:
                    K = kernels[-1]
                centered,means = _center_train_kernel(K)
                dual = next(_positive_definite_path(centered,y-y.mean(),(alpha,)))
                dual -= dual.mean()
                if fast_certified:
                    op = TensorTableOperator(parts,order,native=self.kernel_backend=="native")
                    self.coef_ = op.rmatvec(dual)
                else:
                    A = self.design_.transform(X)
                    self.coef_ = np.asarray(A.T@dual).ravel()
                self.intercept_ = float(y.mean()-means@dual)
            else:
                if fast_certified:
                    for A in _design_orders(parts,order):
                        pass
                else:
                    A = self.design_.transform(X)
                self.coef_,self.intercept_ = next(_ridge_path(A,y,(alpha,),owned_gram=adaptive_large))
        return self

    def _adaptive_full_fallback(self,X,y):
        """Repeat the numerical full grid, without approximate selection."""
        attempt = {"screening":dict(self.screening_diagnostics_),
                   "bounds":dict(self.certificate_bounds_),
                   "matrix_free":list(self.matrix_free_diagnostics_)}
        reference = InterpolatedStateRegressor(
            random_state=self.random_state,max_order=self.max_order,solver="direct",
            kernel_backend=self.kernel_backend,large_solver="matrix_free",
            krylov_steps=self.krylov_steps,native_threads=self.native_threads).fit(X,y)
        for name,value in vars(reference).items():
            if name.endswith("_"):
                setattr(self,name,value)
        self.adaptive_attempt_ = attempt
        self.screening_diagnostics_["fallback_full_grid"] = True
        return self

    def predict(self, X):
        X = self._input(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("interpolated state input feature count mismatch")
        if getattr(self,"matrix_free_refit_",False):
            operator = TensorTableOperator(self.design_.feature_parts(X),self.design_.order,
                                           native=self.kernel_backend=="native")
            return operator@self.coef_ + self.intercept_
        return self.design_.transform(X) @ self.coef_ + self.intercept_
