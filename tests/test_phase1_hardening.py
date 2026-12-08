import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from cerm import verify_export
from cerm.legacy import CERMClassifier, CERMRegressor
from cerm.errors import CERMParameterError
from cerm._internal.cerm_fused_regression import FusedResidualCERMRegressor
from cerm.native_runtime import load_native_predictor
from cerm.validation import validate_estimator_parameters


def _record(path, name=None):
    payload = path.read_bytes()
    return {"file": name or path.name, "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest()}


def _manifest(folder, record):
    path = folder / "manifest.json"
    path.write_text(json.dumps({"format": "cerm-python-package-v2",
                                "model": {"json": record}}))
    return path


def test_export_rejects_parent_absolute_missing_hash_and_symlink(tmp_path):
    folder = tmp_path / "bundle"
    folder.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"not an artifact")
    for name in ("../outside", str(outside)):
        with pytest.raises(ValueError, match="escapes"):
            verify_export(_manifest(folder, _record(outside, name)))
    try:
        (folder / "link").symlink_to(outside)
    except (OSError, NotImplementedError):
        pass  # Windows installations may disallow symlinks.
    else:
        with pytest.raises(ValueError, match="escapes"):
            verify_export(_manifest(folder, _record(outside, "link")))
    inside = folder / "model.json"
    inside.write_bytes(b"{}")
    record = _record(inside)
    assert verify_export(_manifest(folder, record))["model"]["json"] == record
    for key in ("sha256", "bytes"):
        incomplete = dict(record)
        del incomplete[key]
        with pytest.raises(ValueError, match="requires"):
            verify_export(_manifest(folder, incomplete))


def test_native_symbol_rejected_before_loading(tmp_path):
    with pytest.raises(ValueError, match="symbol"):
        load_native_predictor(tmp_path / "does-not-exist", symbol="arbitrary")


@pytest.mark.parametrize("name", ["subsample", "ranking_l2", "max_memory_mb"])
def test_bad_numeric_parameter_is_parameter_error(name):
    estimator = CERMClassifier()
    estimator.set_params(**{name: "bad"})
    with pytest.raises(CERMParameterError, match=name):
        validate_estimator_parameters(estimator)


def test_validation_encoding_independent_of_held_targets():
    rng = np.random.default_rng(42)
    n = 80
    X = pd.DataFrame({"category": [str(i % 20) for i in range(n)],
                      "x": rng.normal(size=n)})
    y = rng.normal(size=n)
    train, valid = np.arange(60), np.arange(60, 80)
    model = FusedResidualCERMRegressor(category_policy="ordered")
    full = model._fit_input_adapter(X, y, None)
    _, train_a, valid_a = model._selection_partition(full, X, y, train, valid, None)
    altered = y.copy()
    altered[valid] += 1000.0
    full_b = model._fit_input_adapter(X, altered, None)
    _, train_b, valid_b = model._selection_partition(full_b, X, altered, train, valid, None)
    np.testing.assert_array_equal(train_a, train_b)
    np.testing.assert_array_equal(valid_a, valid_b)


def test_constant_residual_falls_back_to_mean():
    X = np.tile(np.arange(3, dtype=float), (40, 1))
    y = np.full(len(X), 7.0)
    model = CERMRegressor(max_features=3, max_interaction_features=2,
                          max_pairs=0, random_state=42).fit(X, y)
    assert model.selected_kind_ == "current_mean"
    np.testing.assert_allclose(model.predict(X), y, atol=1e-8, rtol=0)


def test_bundle_manifest_rejects_child_escape(tmp_path):
    root = tmp_path / "bundle"
    root.mkdir()
    outside = tmp_path / "manifest.json"
    outside.write_text(json.dumps({"format": "cerm-constant-binary-v1", "probability": .5}))
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({
        "format": "cerm-program-bundle-v1", "n_outputs": 1,
        "heads": [{"index": 0, "directory": "..", "manifest": "manifest.json",
                   "manifest_sha256": hashlib.sha256(outside.read_bytes()).hexdigest()}],
    }))
    with pytest.raises(ValueError, match="escapes"):
        verify_export(manifest)


def test_compiled_manifest_rejects_unrecognized_symbol(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"format": "cerm-compiled-program-v2", "symbol": "other"}))
    with pytest.raises(ValueError, match="symbol"):
        verify_export(manifest)
