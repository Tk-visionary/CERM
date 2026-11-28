"""Numerical parity of the optimized interpolated-state training paths."""
import numpy as np
import pytest
from scipy import linalg, sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from cerm._internal.cerm_interpolated_regression import (
    InterpolatedStateDesign, InterpolatedStateRegressor, _ALPHAS,
    _design_orders, _kernel_orders, _kernel_ridge_predictions,
    _positive_definite_path, _ridge_path, _table_widths, _tridiagonal_path,
)


def test_implicit_tensor_grams_match_explicit_with_constant_and_extrapolated_features():
    rng = np.random.default_rng(128)
    train = rng.uniform(-2, 2, (51, 4))
    train[:, 1] = 1.
    valid = rng.uniform(-5, 5, (19, 4))
    valid[:, 1] = 1.
    for degree in (1, 3):
        design = InterpolatedStateDesign(9, degree, 3).fit(train)
        left, right = design.feature_parts(train), design.feature_parts(valid)
        paths = zip(_design_orders(left, 3), _design_orders(right, 3),
                    _kernel_orders(left, left, 3), _kernel_orders(right, left, 3),
                    _table_widths(left, 3))
        for A, B, gram, cross, width in paths:
            assert A.shape[1] == B.shape[1] == width
            np.testing.assert_allclose(gram, (A @ A.T).toarray(), atol=2e-14, rtol=0)
            np.testing.assert_allclose(cross, (B @ A.T).toarray(), atol=2e-14, rtol=0)


@pytest.mark.parametrize("shape", [(91, 14), (35, 105)])
def test_primal_dual_path_matches_direct_ridge(shape):
    rng = np.random.default_rng(214)
    A = sparse.csr_matrix(rng.normal(size=shape))
    A[:, 0] = 1.
    A[:, 1] = A[:, 2]
    y = rng.normal(size=shape[0])
    for alpha, (coef, intercept) in zip(_ALPHAS, _ridge_path(A, y, _ALPHAS)):
        reference = Ridge(alpha=alpha, solver="cholesky").fit(A.toarray(), y)
        np.testing.assert_allclose(A @ coef + intercept, reference.predict(A.toarray()),
                                   atol=2e-10, rtol=0)


def test_shifted_tridiagonal_path_matches_direct_system_and_residual():
    rng = np.random.default_rng(23)
    A = rng.normal(size=(400, 31))
    gram = A @ A.T
    rhs = rng.normal(size=len(A))
    shifted = _tridiagonal_path(gram, rhs, _ALPHAS)
    selected = list(_positive_definite_path(gram, rhs, _ALPHAS))
    for alpha, solution, automatic in zip(_ALPHAS, shifted, selected):
        system = gram + alpha * np.eye(len(A))
        reference = linalg.solve(system, rhs, assume_a="pos")
        np.testing.assert_allclose(solution, reference, atol=2e-6, rtol=2e-8)
        np.testing.assert_allclose(system @ solution, rhs, atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(automatic, solution, atol=2e-8, rtol=0)


def test_kernel_ridge_validation_and_intercept():
    rng = np.random.default_rng(44)
    train, valid = rng.normal(size=(55, 4)), rng.normal(size=(20, 4))
    y = rng.normal(size=len(train)) + 20
    design = InterpolatedStateDesign(5, 3, 3).fit(train)
    A, B = design.transform(train), design.transform(valid)
    left, right = design.feature_parts(train), design.feature_parts(valid)
    K = list(_kernel_orders(left, left, 3))[-1]
    cross = list(_kernel_orders(right, left, 3))[-1]
    for alpha, prediction in zip(_ALPHAS, _kernel_ridge_predictions(K, cross, y, _ALPHAS)):
        coef, intercept = next(_ridge_path(A, y, (alpha,)))
        np.testing.assert_allclose(prediction, B @ coef + intercept, atol=1e-10, rtol=0)


def test_full_grid_matches_materialized_reference():
    rng = np.random.default_rng(88)
    X = rng.uniform(-1, 1, (110, 3))
    y = X[:, 0] * X[:, 1] + .7 * X[:, 2]**2 + .05 * rng.normal(size=len(X))
    seed = 23
    model = InterpolatedStateRegressor(random_state=seed).fit(X, y)
    train, valid = train_test_split(np.arange(len(X)), test_size=.25, random_state=seed+97)
    reference = {}
    for knots in (5, 9, 17):
        for degree in (1, 3):
            for order in range(1, (2 if knots > 9 else 3)+1):
                design = InterpolatedStateDesign(knots, degree, order).fit(X[train])
                A, B = design.transform(X[train]), design.transform(X[valid])
                K = (A @ A.T).toarray()
                mean = K.mean(axis=0)
                K -= mean[:, None]
                K -= mean[None, :]
                K += mean.mean()
                values, vectors = linalg.eigh(K)
                yc = y[train] - y[train].mean()
                for alpha in _ALPHAS:
                    dual = vectors @ ((vectors.T @ yc) / (np.maximum(values, 0) + alpha))
                    dual -= dual.mean()
                    coef = np.asarray(A.T @ dual).ravel()
                    intercept = y[train].mean() - np.mean(A @ coef)
                    reference[knots, degree, order, alpha] = np.sqrt(
                        np.mean((B @ coef + intercept - y[valid])**2))
    assert len(model.selection_rows_) == model.full_search_evaluations_ == 64
    for rmse, _, knots, degree, order, alpha in model.selection_rows_:
        np.testing.assert_allclose(rmse, reference[knots, degree, order, alpha],
                                   atol=1e-10, rtol=0)


def test_large_row_budget_uses_primal_or_sparse_fallback(monkeypatch):
    from cerm._internal import cerm_interpolated_regression as module

    monkeypatch.setattr(module, "_DENSE_SYSTEM_LIMIT", 10)
    rng = np.random.default_rng(13)
    A = sparse.csr_matrix(rng.normal(size=(40, 20)))
    y = rng.normal(size=40)
    alpha = .1
    coef, intercept = next(_ridge_path(A, y, (alpha,)))
    ref = Ridge(alpha=alpha, solver="lsqr", tol=1e-5, max_iter=1500).fit(A, y)
    np.testing.assert_allclose(coef, ref.coef_, atol=1e-12, rtol=0)
    np.testing.assert_allclose(intercept, ref.intercept_, atol=1e-12, rtol=0)


def test_dual_candidates_do_not_materialize_tensor_designs(monkeypatch):
    from cerm._internal import cerm_interpolated_regression as module

    rng = np.random.default_rng(512)
    X = rng.normal(size=(90, 5))
    y = X[:, 0]*X[:, 1] + X[:, 2]**2 + .1*rng.normal(size=len(X))
    calls = []
    original = module._row_tensor
    def count(left, right):
        calls.append((left.shape[0], left.shape[1], right.shape[1]))
        return original(left, right)
    monkeypatch.setattr(module, "_row_tensor", count)
    model = InterpolatedStateRegressor(random_state=17).fit(X, y)
    assert model.selection_solver_counts_["kernel"] > 0
    assert model.selection_evaluations_ == model.full_search_evaluations_
    # All pair/triple candidates are dual at this small sample size. Tensor
    # construction is permitted only on the final full-data refit.
    assert all(n == len(X) for n, _, _ in calls)
    assert np.isfinite(model.predict(X)).all()
