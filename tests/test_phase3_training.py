import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import check_grad
from sklearn.datasets import make_friedman1

from cerm._internal.cerm_safe_screening import screened_mean_mi_pairs
from cerm._internal.cerm_weighted_representation import rank_pairs
from cerm._internal.cerm_threshold_objective import (
    ImplicitColumnDesign, chunked_threshold_objective, transfer_warm_start,
)
from cerm._internal.cerm_training_core_runtime import (
    TrainingCoreUnavailable, load_native_training_core,
)
from cerm._internal.cerm_fused_regression import FusedResidualCERMRegressor, FusedThresholdHead
from cerm._internal.cerm_fused_regression_semantic import semantic_program_from_fused_regressor


@pytest.mark.parametrize("weighted", [False, True])
def test_screened_ranking_matches_exhaustive(weighted):
    for seed in range(12):
        rng = np.random.default_rng(seed)
        states = rng.integers(0, 5, size=(160, 12))
        states[:, 5:] = 0
        labels = np.column_stack([
            (states[:, 0] == states[:, 1]), states[:, 2] > 2,
            np.zeros(len(states)),
        ]).astype(np.int64)
        weights = rng.random(len(states)) if weighted else None
        if weighted:
            weights[::9] = 0
        expected = rank_pairs(states, labels, "multilabel", 3, 12, "mean", weights)
        actual, stats = screened_mean_mi_pairs(states, labels, 3, 12, weights)
        assert actual == expected
        assert stats["evaluated"] + stats["screened"] == stats["eligible"]
        assert stats["screened"] > 0


def _objective_case():
    rng = np.random.default_rng(71)
    base = sparse.csr_matrix(rng.integers(0, 2, size=(44, 9)), dtype=float)
    columns = np.array([6, 0, 3, 8])
    y = rng.integers(0, 2, size=(44, 5)).astype(float)
    basis = rng.random((5, 3))
    weights = rng.uniform(.1, 2, len(y))
    theta = rng.normal(scale=.3, size=1 + 3 + len(columns) * 3)
    return base, columns, y, basis, weights, theta


def test_implicit_chunked_objective_and_gradient():
    base, cols, y, basis, weights, theta = _objective_case()
    implicit = ImplicitColumnDesign(base, cols)
    explicit = base[:, cols]
    np.testing.assert_allclose(implicit @ theta[4:].reshape(4, 3),
                               explicit @ theta[4:].reshape(4, 3), atol=1e-14)
    direct = chunked_threshold_objective(explicit, y, basis, .013, weights, chunk_rows=44)
    chunked = chunked_threshold_objective(implicit, y, basis, .013, weights, chunk_rows=7)
    ref_loss, ref_grad = direct(theta)
    loss, grad = chunked(theta)
    np.testing.assert_allclose(loss, ref_loss, atol=1e-14, rtol=0)
    np.testing.assert_allclose(grad, ref_grad, atol=1e-14, rtol=0)
    assert check_grad(lambda t: chunked(t)[0], lambda t: chunked(t)[1], theta) < 1e-6


def test_native_objective_matches_reference():
    base, cols, y, basis, weights, theta = _objective_case()
    implicit = ImplicitColumnDesign(base, cols)
    ref = chunked_threshold_objective(implicit, y, basis, .013, weights)
    try:
        native = load_native_training_core().fused_threshold_objective(
            implicit, y, basis, .013, weights
        )
    except (TrainingCoreUnavailable, OSError) as exc:
        pytest.skip(str(exc))
    a, da = ref(theta)
    b, db = native(theta)
    np.testing.assert_allclose(a, b, atol=1e-13, rtol=0)
    np.testing.assert_allclose(da, db, atol=1e-13, rtol=0)


def test_warm_start_matches_shared_columns():
    old = np.arange(1 + 2 + 3 * 2, dtype=float)
    new = transfer_warm_start(old, [4, 2, 6], [6, 0, 4], 2)
    np.testing.assert_array_equal(new[:3], old[:3])
    np.testing.assert_array_equal(new[3:].reshape(3, 2), [old[7:9], [0, 0], old[3:5]])


@pytest.mark.parametrize("backend", ["efficient", "native"])
def test_fused_training_backend_end_to_end(backend):
    X, y = make_friedman1(n_samples=700, n_features=6, noise=.4, random_state=19)
    model = FusedResidualCERMRegressor(
        small_n_threshold=0, max_features=6, max_interaction_features=6, max_pairs=2,
        min_relative_improvement=-1, parsimony_rmse_fraction=0,
        training_backend=backend, monotone_survival=True, random_state=19,
    ).fit(X, y)
    assert model.fit_diagnostics_["warm_started_candidates"] > 0
    assert model.fit_diagnostics_["screening"]["eligible"] == 15
    pred = model.predict(X[:31])
    assert np.isfinite(pred).all()
    np.testing.assert_allclose(semantic_program_from_fused_regressor(model).predict(X[:31]),
                               pred, atol=1e-12, rtol=0)


def test_backend_optimization_objectives_agree():
    base, cols, y, _, weights, _ = _objective_case()
    thresholds = np.linspace(-1., 1., y.shape[1])
    explicit = base[:, cols]
    implicit = ImplicitColumnDesign(base, cols)
    head = FusedThresholdHead(training_backend="reference", tol=1e-10, max_iter=500)
    reference = head.fit(explicit, y, thresholds, -2, 2, weights)
    for backend in ("efficient", "native"):
        candidate = FusedThresholdHead(training_backend=backend, tol=1e-10, max_iter=500)
        candidate.fit(implicit, y, thresholds, -2, 2, weights)
        np.testing.assert_allclose(candidate.optimize_result_.fun,
                                   reference.optimize_result_.fun, atol=1e-10, rtol=0)
        np.testing.assert_allclose(candidate.predict_survival(implicit),
                                   reference.predict_survival(explicit), atol=2e-5, rtol=0)
