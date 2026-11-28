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


def _ridge_path(A, y, alphas):
    """Reuse the centered dual eigensystem for a regularization path.

    The dual system is capped at 2,000 rows. Larger training partitions use
    sparse LSQR and never allocate an unbounded dense Gram matrix.
    """
    if A.shape[0] > 2000:
        for alpha in alphas:
            model = Ridge(alpha=alpha, solver="lsqr", tol=1e-5, max_iter=1500).fit(A, y)
            yield model.coef_, float(model.intercept_)
        return
    K = (A @ A.T).toarray()
    means = K.mean(axis=0)
    K -= means[:, None]
    K -= means[None, :]
    K += means.mean()
    eigenvalues, vectors = linalg.eigh(K, check_finite=False, driver="evd")
    eigenvalues = np.maximum(eigenvalues, 0.)
    ymean = float(np.mean(y))
    coordinates = vectors.T @ (y - ymean)
    for alpha in alphas:
        dual = vectors @ (coordinates / (eigenvalues + alpha))
        # Center the dual coefficients explicitly to enforce an unpenalized
        # intercept despite roundoff in the null eigenvector.
        dual -= dual.mean()
        coef = np.asarray(A.T @ dual).ravel()
        intercept = ymean - float(np.mean(A @ coef))
        yield coef, intercept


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

    def transform(self, X):
        parts = [
            sparse.csr_matrix(np.ones((len(X), 1))) if spline is None
            else sparse.csr_matrix(spline.transform(X[:, j:j+1]))
            for j, spline in enumerate(self.splines_)
        ]
        blocks = list(parts)
        # Extra penalty on higher-order interactions; keep the regularizer
        # interpretable as ridge on the weighted state tables.
        for order in range(2, self.order+1):
            for indices in combinations(range(len(parts)), order):
                block = parts[indices[0]]
                for j in indices[1:]:
                    block = _row_tensor(block, parts[j])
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
        candidates = [(knots, degree, order)
                      for knots in (5, 9, 17) for degree in (1, 3)
                      for order in range(1, max_order+1)
                      if order < 3 or knots <= 9]
        for knots, degree, order in candidates:
            design = InterpolatedStateDesign(knots, degree, order).fit(X[train])
            A, B = design.transform(X[train]), design.transform(X[valid])
            alphas = (.001, .01, .1, 1.0)
            for alpha, (coef, intercept) in zip(alphas, _ridge_path(A, y[train], alphas)):
                rmse = float(np.sqrt(np.mean((B @ coef + intercept - y[valid])**2)))
                rows.append((rmse, A.shape[1], knots, degree, order, alpha))
        best = min(rows)
        _, _, knots, degree, order, alpha = best
        self.selection_ = best
        self.selection_rows_ = rows
        self.n_features_in_ = X.shape[1]
        self.design_ = InterpolatedStateDesign(knots, degree, order).fit(X)
        A = self.design_.transform(X)
        self.coef_, self.intercept_ = next(_ridge_path(A, y, (alpha,)))
        return self

    def predict(self, X):
        X = self._input(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("interpolated state input feature count mismatch")
        return self.design_.transform(X) @ self.coef_ + self.intercept_
