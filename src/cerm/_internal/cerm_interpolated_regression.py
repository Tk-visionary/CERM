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


def _positive_definite_path(gram, rhs, alphas):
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
    if n >= 384 and len(alphas) >= 3:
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


def _ridge_path(A, y, alphas):
    """Exact centered ridge in the smaller bounded dense coordinate space."""
    n, p = A.shape
    ymean = float(np.mean(y))
    yc = y - ymean
    if p <= n and p <= _DENSE_SYSTEM_LIMIT:
        mean = np.asarray(A.mean(axis=0)).ravel()
        gram = (A.T @ A).toarray() - n * np.outer(mean, mean)
        rhs = np.asarray(A.T @ yc).ravel()
        for coef in _positive_definite_path(gram, rhs, alphas):
            yield coef, ymean - float(mean @ coef)
    elif n <= _DENSE_SYSTEM_LIMIT:
        K, means = _center_train_kernel((A @ A.T).toarray())
        for dual in _positive_definite_path(K, yc, alphas):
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


def _kernel_ridge_predictions(K, cross, y, alphas):
    centered, means = _center_train_kernel(K)
    centered_cross = _center_cross_kernel(cross, means)
    ymean = float(np.mean(y))
    for dual in _positive_definite_path(centered, y - ymean, alphas):
        # Enforce the intercept constraint explicitly.
        dual -= dual.mean()
        yield ymean + centered_cross @ dual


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

    def __init__(self, random_state=17, max_order=3):
        self.random_state = random_state
        self.max_order = max_order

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
        train, valid = train_test_split(np.arange(len(X)), test_size=.25,
                                        random_state=self.random_state + 97)
        rows = []
        # Fixed search space, shared across datasets. Triple tables limited
        # to low dimensions and small knot counts to bound model size.
        max_order = min(self.max_order, 3 if X.shape[1] <= 6 else 2, X.shape[1])
        y_train, y_valid = y[train], y[valid]
        n = len(train)
        self.selection_solver_counts_ = {"primal": 0, "kernel": 0, "sparse": 0}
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
                for alpha, (coef, intercept) in zip(_ALPHAS, _ridge_path(A, y_train, _ALPHAS)):
                    rmse = float(np.sqrt(np.mean((B @ coef + intercept - y_valid)**2)))
                    rows.append((rmse, A.shape[1], knots, degree, order, alpha))
            # Drop materialized primal candidates before dense kernel work.
            del A_iter, B_iter
            if primal_orders:
                del A, B
            if primal_orders < last_order:
                train_kernels = _kernel_orders(left, left, last_order)
                valid_kernels = _kernel_orders(right, left, last_order)
                for order, (K, cross) in enumerate(zip(train_kernels, valid_kernels), 1):
                    if order <= primal_orders or order not in orders:
                        continue
                    self.selection_solver_counts_["kernel"] += 1
                    for alpha, prediction in zip(_ALPHAS, _kernel_ridge_predictions(K, cross, y_train, _ALPHAS)):
                        rmse = float(np.sqrt(np.mean((prediction - y_valid)**2)))
                        rows.append((rmse, widths[order-1], knots, degree, order, alpha))
                del train_kernels, valid_kernels, K, cross
        self.selection_evaluations_ = len(rows)
        self.full_search_evaluations_ = sum(map(len, grid.values())) * len(_ALPHAS)
        best = min(rows)
        _, _, knots, degree, order, alpha = best
        self.selection_ = best
        self.selection_rows_ = rows
        self.n_features_in_ = X.shape[1]
        self.design_ = InterpolatedStateDesign(knots, degree, order).fit(X)
        A = self.design_.transform(X)
        if len(X) < A.shape[1] and len(X) <= _DENSE_SYSTEM_LIMIT:
            parts = self.design_.feature_parts(X)
            for K in _kernel_orders(parts, parts, order):
                pass
            centered, means = _center_train_kernel(K)
            dual = next(_positive_definite_path(centered, y - y.mean(), (alpha,)))
            dual -= dual.mean()
            self.coef_ = np.asarray(A.T @ dual).ravel()
            self.intercept_ = float(y.mean() - means @ dual)
        else:
            self.coef_, self.intercept_ = next(_ridge_path(A, y, (alpha,)))
        return self

    def predict(self, X):
        X = self._input(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("interpolated state input feature count mismatch")
        return self.design_.transform(X) @ self.coef_ + self.intercept_
