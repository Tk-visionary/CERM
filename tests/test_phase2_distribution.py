import numpy as np
from sklearn.isotonic import IsotonicRegression

from cerm._internal.cerm_survival import choose_resolution_caps, project_survival
from cerm._internal.cerm_fused_regression import FusedResidualCERMRegressor
from cerm._internal.cerm_fused_regression_semantic import semantic_program_from_fused_regressor
from cerm._internal.cerm_fused_regression_native_codegen import compile_fused_regression_native
from cerm._internal.cerm_weighted_representation import WeightedNestedQuantileEncoder
from cerm.legacy import CERMRegressor
from sklearn.base import clone


def test_isotonic_projection_matches_reference():
    rng = np.random.default_rng(17)
    raw = rng.random((40, 12))
    actual = project_survival(raw)
    reference = np.vstack([
        IsotonicRegression(increasing=False).fit_transform(np.arange(raw.shape[1]), row)
        for row in raw
    ])
    np.testing.assert_allclose(actual, reference, atol=2e-15, rtol=0)
    assert np.all(np.diff(actual, axis=1) <= 0)
    np.testing.assert_allclose(project_survival(actual), actual, atol=2e-15, rtol=0)


def test_adaptive_caps_coarsen_nested_codes():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(200, 4))
    labels = np.column_stack([X[:, 0] > 0, X[:, 0] > 1]).astype(np.int64)
    encoder = WeightedNestedQuantileEncoder(max_bins=16, levels=(4, 8, 16))
    states = encoder.fit_transform(X)
    caps = choose_resolution_caps(encoder, states, labels)
    mapped = encoder.transform(X)
    assert caps.shape == (4,)
    assert np.all(np.isin(caps, (4, 8, 16)))
    assert np.any(caps < 16)
    for col, cap in enumerate(caps):
        for level in encoder.levels:
            if level >= cap:
                np.testing.assert_array_equal(mapped[level][:, col], mapped[cap][:, col])
    assert clone(CERMRegressor(monotone_survival=True, adaptive_state_resolution=True)).monotone_survival


def test_monotone_semantic_native_parity(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(350, 4))
    y = 4.0 * np.sin(3 * X[:, 0]) * (X[:, 1] > 0) + rng.normal(scale=.1, size=len(X))
    # Forced promotion exercises the experimental lowering irrespective of the
    # data-dependent conservative gate, whose default is tested separately.
    model = FusedResidualCERMRegressor(
        max_features=4, max_interaction_features=4, max_pairs=2,
        small_n_threshold=0, min_relative_improvement=-1,
        parsimony_rmse_fraction=0, monotone_survival=True,
        adaptive_state_resolution=True, random_state=1,
    ).fit(X, y)
    assert model.selected_kind_ == "fused"
    semantic = semantic_program_from_fused_regressor(model)
    assert semantic.metadata["format"] == "cerm-fused-residual-regression-v2"
    survival = model.predict_survival(X[:20])
    assert np.all(np.diff(survival, axis=1) <= 0)
    np.testing.assert_allclose(semantic.predict_survival(X[:20]), survival, atol=1e-12, rtol=0)
    np.testing.assert_allclose(semantic.predict(X[:20]), model.predict(X[:20]), atol=1e-12, rtol=0)
    compiled = compile_fused_regression_native(model, tmp_path / "monotone")
    np.testing.assert_allclose(compiled.predict(X[:20]), model.predict(X[:20]), atol=1e-12, rtol=0)


def test_monotone_raw_export_native_parity(tmp_path):
    rng = np.random.default_rng(22)
    X = rng.normal(size=(180, 4))
    y = X[:, 0] * X[:, 1] + .3 * rng.normal(size=len(X))
    model = FusedResidualCERMRegressor(
        max_features=4, max_interaction_features=4, max_pairs=2,
        small_n_min_oof_improvement=-1, monotone_survival=True, random_state=22,
    ).fit(X, y)
    assert model.selected_kind_ == "raw_fused"
    semantic = semantic_program_from_fused_regressor(model)
    assert semantic.metadata["format"] == "cerm-fused-residual-regression-v2"
    np.testing.assert_allclose(semantic.predict(X[:20]), model.predict(X[:20]), atol=1e-12, rtol=0)
    compiled = compile_fused_regression_native(model, tmp_path / "monotone_raw")
    np.testing.assert_allclose(compiled.predict(X[:20]), model.predict(X[:20]), atol=1e-12, rtol=0)
