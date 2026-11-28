"""Exercise every Python fence and parse every shell fence in public docs.

Network/package installation and release commands are intentionally not run.
Each page gets isolated data and a temporary working directory. Missing
context, an unmarked expected exception, or new broken fences fail CI.
"""
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

import cerm
from cerm import CERMClassifier, CERMParameterError, CERMRegressor, get_tunable_params

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^\x60{3}(\w+)[ \t]*\n(.*?)^\x60{3}[ \t]*$", re.M | re.S)
DOCUMENTS = [*sorted(ROOT.glob("*.md")), *sorted((ROOT / "docs").rglob("*.md"))]


def blocks(document, languages):
    return [(m.group(1), m.group(2), document.read_text(encoding="utf-8")[:m.start()].count("\n") + 1)
            for m in FENCE.finditer(document.read_text(encoding="utf-8"))
            if m.group(1) in languages]


PYTHON_DOCS = [p for p in DOCUMENTS if blocks(p, {"python", "py"})]
SHELL_BLOCKS = [(p, body, line) for p in DOCUMENTS
                for _, body, line in blocks(p, {"bash", "sh", "shell"})]


def initial_scope(document):
    """Small deterministic fixture for examples that assume user data."""
    rng = np.random.default_rng(104)
    X = rng.normal(size=(120, 4))
    y = (X[:, 0] + .4 * X[:, 1] + .2 * rng.normal(size=len(X)) > 0).astype(int)
    y_reg = 3 * X[:, 0] + X[:, 1] ** 2 + .1 * rng.normal(size=len(X))
    if document.name == "fused_regression.md":
        y = y_reg
    return {
        "X": X[:96], "y": y[:96], "X_train": X[:96], "y_train": y[:96],
        "X_test": X[96:], "y_test": y[96:], "weights": np.ones(96),
        "X_reg": X[:96], "y_reg": y_reg[:96], "X_reg_test": X[96:],
        "model": CERMClassifier(random_state=42),
        "param_grid": {"max_features": [2, 4]},
    }


@pytest.mark.parametrize("document", PYTHON_DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_all_python_examples(document, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scope = initial_scope(document)
    # Inspection examples assume a fitted estimator; error examples assume
    # an unfitted estimator for resource preflight.
    if document.name == "inspection.md":
        scope["model"].fit(scope["X"], scope["y"])
    with threadpool_limits(limits=1):
        for _, block, line in blocks(document, {"python", "py"}):
            code = compile(block, f"{document.relative_to(ROOT)}:{line}", "exec")
            expected = re.findall(r"(?m)^# docs-test: raises (\w+)$", block)
            if expected:
                assert len(expected) == 1
                exception = getattr(cerm, expected[0])
                assert issubclass(exception, Exception)
                with pytest.raises(exception):
                    exec(code, scope)
            else:
                exec(code, scope)
    if document.name in {"README.md", "getting_started.md"}:
        assert (tmp_path / "cerm_model.joblib").is_file()
        assert (tmp_path / "cerm_export" / "manifest.json").is_file()
        assert isinstance(scope["model"], CERMClassifier)
    if document.name == "getting_started.md":
        assert isinstance(scope["regressor"], CERMRegressor)
        assert np.isfinite(scope["prediction"]).all()
        assert scope["prediction"].shape == scope["y_reg_test"].shape
    if document.name == "parameters.md":
        # Execute the documented Optuna suggestion function without installing
        # an undeclared optional dependency.
        class Trial:
            def suggest_categorical(self, name, choices):
                return choices[0]

            def suggest_int(self, name, low, high, **kwargs):
                return low

            def suggest_float(self, name, low, high, **kwargs):
                return low

        CERMClassifier(**scope["suggest_cerm"](Trial()))


@pytest.mark.parametrize("document,body,line", SHELL_BLOCKS,
                         ids=[f"{p.relative_to(ROOT)}:{line}" for p, _, line in SHELL_BLOCKS])
def test_shell_example_syntax(document, body, line):
    # POSIX shell syntax only, without side effects (network, installs,
    # Git operations or changes to the test environment).
    shell = shutil.which("sh")
    if shell is None:
        pytest.skip("POSIX shell unavailable on this platform")
    result = subprocess.run([shell, "-n"], input=body, text=True, capture_output=True)
    assert result.returncode == 0, f"{document}:{line}: {result.stderr}"


def test_documented_alias_resolution_and_failure():
    assert CERMClassifier(state_detail="coarse", max_bins=16).max_bins == 4
    conflict = CERMClassifier(state_detail="coarse", max_bins=8)
    with pytest.raises(CERMParameterError, match="conflicts"):
        get_tunable_params(conflict)
    X = np.arange(80., dtype=float).reshape(40, 2)
    with pytest.raises(ValueError, match="conflicts"):
        conflict.fit(X, np.arange(40) % 2)
