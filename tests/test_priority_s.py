from decimal import Decimal, localcontext
import numpy as np
import pytest
from sklearn.datasets import make_friedman1

from cerm._internal.cerm_safe_screening import (
    _count_log_interval, _INTERVAL_SCALE, _CountEntropy,
    _chord_conditional_lower, certified_mean_mi_pairs,
)
from cerm._internal.cerm_weighted_representation import rank_pairs
from cerm._internal.cerm_state_design import ReferenceStateEncoder
from cerm._internal.cerm_threshold_objective import (
    StateCodeBank, chunked_threshold_objective,
)
from cerm._internal.cerm_training_core_runtime import (
    load_native_training_core, TrainingCoreUnavailable,
)
from cerm._internal.cerm_fused_regression import FusedResidualCERMRegressor
from cerm._internal.cerm_interpolated_regression import (
    InterpolatedStateRegressor, InterpolatedStateDesign, _ridge_path,
)


def test_fixed_point_bounds_enclose_high_precision_log():
    with localcontext() as ctx:
        ctx.prec = 100
        for count in [0, 1, 2, 3, 7, 16, 99, 1031, 199999]:
            lo, hi = _count_log_interval(count)
            exact = (Decimal(count) * Decimal(count).ln() * _INTERVAL_SCALE
                     if count else Decimal(0))
            assert Decimal(lo) <= exact <= Decimal(hi)


def test_entropy_chords_are_lower_bounds():
    rng = np.random.default_rng(11)
    for _ in range(10):
        totals = rng.integers(0, 400, 30)
        positives = rng.integers(0, totals[:, None] + 1, (30, 9))
        chord = _chord_conditional_lower(totals, positives)
        lo, hi = _CountEntropy(int(totals.sum())).conditional(totals, positives)
        # The exact interval has a few fixed-point units of width, so this
        # check does not demand that the chord be below the *lower* endpoint.
        assert np.all(chord <= hi)
        assert np.all(lo <= hi)
        with localcontext() as ctx:
            ctx.prec = 70
            for j in range(positives.shape[1]):
                exact = Decimal(0)
                for total, pos in zip(totals, positives[:, j]):
                    for count, sign in [(int(total), 1), (int(pos), -1), (int(total-pos), -1)]:
                        if count:
                            exact += sign * Decimal(count) * Decimal(count).ln() * _INTERVAL_SCALE
                assert Decimal(int(chord[j])) <= exact <= Decimal(int(hi[j]))
                assert Decimal(int(lo[j])) <= exact


def test_certified_top_k_and_weighted_fallback():
    for seed in range(8):
        rng = np.random.default_rng(seed)
        states = rng.integers(0, 6, (250, 12))
        z = states[:, 0] * states[:, 1] + rng.normal(size=len(states))
        labels = (z[:, None] > np.quantile(z, np.arange(1, 10)/10)).astype(int)
        actual, info = certified_mean_mi_pairs(states, labels, 4, 12)
        assert actual == rank_pairs(states, labels, "multilabel", 4, 12, "mean")
        assert info["certificate"] == "real_arithmetic_top_k_membership"
        assert info["chord_screened"] > 0
        assert info["threshold_evaluations"] < info["threshold_budget"]
        weights = rng.uniform(.2, 2, len(states))
        actual, info = certified_mean_mi_pairs(states, labels, 4, 12, weights)
        assert actual == rank_pairs(states, labels, "multilabel", 4, 12, "mean", weights)
        assert info["fallback"] == "nonuniform_weights"


def test_certification_fails_open_at_exact_ties():
    states = np.tile(np.arange(10)[:, None] % 2, (1, 4))
    labels = states[:, :1]
    actual, stats = certified_mean_mi_pairs(states, labels, 2, 4)
    assert actual == rank_pairs(states, labels, "multilabel", 2, 4, "mean")
    assert stats["certificate"] == "none"
    assert stats["screened"] == 0


def test_state_code_bank_and_native_gradient():
    rng = np.random.default_rng(101)
    train = rng.integers(0, 6, size=(53, 7), dtype=np.int32)
    train[:, 2] = 0
    valid = rng.integers(0, 8, size=(12, 7), dtype=np.int32)
    encoder = ReferenceStateEncoder().fit(train)
    bank = StateCodeBank(train, valid, encoder.cardinalities_)
    columns = [4, 2, 0, 3]
    design, held = bank.view(columns)
    explicit = encoder.transform(train)[:, bank.encoded_indices(columns)]
    explicit_valid = encoder.transform(valid)[:, bank.encoded_indices(columns)]
    basis = rng.normal(size=(5, 3))
    labels = rng.integers(0, 2, (len(train), 5))
    weights = rng.uniform(.1, 2., len(train))
    theta = rng.normal(scale=.1, size=1 + 3 + design.shape[1] * 3)
    coefs = theta[4:].reshape(-1, 3)
    np.testing.assert_allclose(design @ coefs, explicit @ coefs, atol=1e-14)
    np.testing.assert_allclose(held @ coefs, explicit_valid @ coefs, atol=1e-14)
    z = rng.normal(size=(len(train), 3))
    np.testing.assert_allclose(design.transpose_dot(z), explicit.T @ z, atol=1e-14)
    reference = chunked_threshold_objective(explicit, labels, basis, .03, weights)
    implicit = chunked_threshold_objective(design, labels, basis, .03, weights, chunk_rows=13)
    loss, grad = reference(theta)
    a, b = implicit(theta)
    np.testing.assert_allclose(a, loss, atol=1e-13, rtol=0)
    np.testing.assert_allclose(b, grad, atol=1e-13, rtol=0)
    try:
        native = load_native_training_core().fused_threshold_objective(
            design, labels, basis, .03, weights)
    except (TrainingCoreUnavailable, OSError) as exc:
        pytest.skip(str(exc))
    a, b = native(theta)
    np.testing.assert_allclose(a, loss, atol=1e-13, rtol=0)
    np.testing.assert_allclose(b, grad, atol=1e-13, rtol=0)


@pytest.mark.parametrize("backend", ["efficient", "native"])
def test_shared_residual_fit_does_not_build_csr_bank(monkeypatch, backend):
    from cerm.training_graph import EncodedColumnBank

    def forbidden(*args, **kwargs):
        raise AssertionError("residual CSR bank must not be built")
    monkeypatch.setattr(EncodedColumnBank, "build", forbidden)
    X, y = make_friedman1(n_samples=400, n_features=6, noise=.2, random_state=19)
    model = FusedResidualCERMRegressor(
        small_n_threshold=0, max_pairs=2, max_features=6,
        max_interaction_features=6, training_backend=backend,
        min_relative_improvement=-1., random_state=19,
    ).fit(X, y)
    assert model.fit_diagnostics_["residual_design_storage"] == "state_codes"
    assert np.isfinite(model.predict(X[:30])).all()


def test_interpolated_table_partition_and_predict():
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, (100, 2))
    X[:, 1] = 0
    design = InterpolatedStateDesign(5, 3, 2).fit(X)
    matrix = design.transform(X)
    # One main table per feature plus one pair table; each sums to one.
    np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel(), 3., atol=1e-12)
    y = 3 * X[:, 0] ** 2 + .1 * rng.normal(size=len(X))
    model = InterpolatedStateRegressor(random_state=19, max_order=2).fit(X, y)
    assert np.isfinite(model.predict(X)).all()
    assert np.sqrt(np.mean((model.predict(X) - y) ** 2)) < .3


def test_interpolated_dual_path_matches_primal_ridge():
    from scipy import sparse
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(13)
    A = sparse.csr_matrix(rng.normal(size=(80, 110)))
    y = rng.normal(size=80)
    alphas = (.001, .1, 1.)
    for alpha, (coef, intercept) in zip(alphas, _ridge_path(A, y, alphas)):
        reference = Ridge(alpha=alpha, solver="cholesky").fit(A.toarray(), y)
        np.testing.assert_allclose(coef, reference.coef_, atol=1e-10, rtol=0)
        np.testing.assert_allclose(intercept, reference.intercept_, atol=1e-10, rtol=0)
