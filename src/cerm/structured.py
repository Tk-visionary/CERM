"""Structured adaptive estimators for finite numeric tabular data."""
from __future__ import annotations

from numbers import Integral
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets, unique_labels
from sklearn.utils.validation import check_is_fitted, validate_data
from threadpoolctl import threadpool_limits


def _check_seed(seed):
    if not isinstance(seed, Integral) or not 0 <= seed <= 2**32 - 100000:
        raise ValueError("random_state must be a nonnegative integer below 2**32-99999")
    return int(seed)


def _check_width(X):
    if X.shape[1] > 64:
        raise ValueError("Structured adaptive estimators currently support at most 64 features")


class CERMStructuredRegressor(RegressorMixin, BaseEstimator):
    """Alpha Stage182 structured regression engine.

    Combines hierarchical conditional Gram growth, region-dependent spline
    functions, adaptive residual geometry, and sampled-origin joint
    coefficient refinement. Structure is chosen on a fixed 20% inner
    holdout; all supplied training rows are used for the final fit.

    Finite dense numeric X, 1--64 features, at least 20 training rows,
    a single continuous target. No sample weights or native categorical
    encoding. The fitted residual correction retains training coordinates
    and targets, and has worst-case quadratic neighbor-query cost. Trusted
    pickle/joblib persistence only; no compiled/portable export.

    Parameters
    ----------
    random_state : int, default=0
        Nonnegative deterministic seed.
    """

    def __init__(self, *, random_state=0):
        self.random_state = random_state

    def fit(self, X, y):
        """Compile the selected representation and refit its coefficients."""
        seed = _check_seed(self.random_state)
        X, y = validate_data(
            self, X, y, dtype=np.float64, y_numeric=True, ensure_min_samples=20, copy=True
        )
        _check_width(X)
        y = np.asarray(y, dtype=np.float64).copy()
        if not np.isfinite(y).all():
            raise ValueError("y must be finite")
        from ._internal.structured.model179 import Model

        # Match the benchmarked Stage182 tight256 size-adaptive policy.
        large = len(X) >= 1000
        with threadpool_limits(limits=1):
            if np.ptp(y) == 0:
                engine = None
                constant = float(y[0])
            else:
                engine = Model(
                    seed, keep=2, cap=256, eps=.4,
                    mode="hatevo64" if large else "hatstopc64",
                    steps=1 if large else 3, joint_cap=256,
                ).fit(X, y)
                constant = None
        self._engine_ = engine
        self._constant_ = constant
        self.fit_diagnostics_ = {
            "engine": "structured_stage182",
            "loss": "squared",
            "coefficient_solver": "quadratic_moments",
            "selected_residual_views": 0 if engine is None else len(engine.recipe),
            "timing": {} if engine is None else dict(engine.timing),
        }
        return self

    def predict(self, X):
        """Evaluate the fitted function without any coefficient refitting."""
        check_is_fitted(self, "_engine_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        if self._engine_ is None:
            return np.full(len(X), self._constant_)
        with threadpool_limits(limits=1):
            return self._engine_.predict(X)


class CERMAdaptiveClassifier(ClassifierMixin, BaseEstimator):
    """Alpha adaptive binary classifier with a shared structured basis.

    The initial representation is compiled by the Stage186 engine; the
    coefficients use Stage188's adaptive-accuracy Newton/PCG solver.
    The default adds Stage191 guarded histogram logit corrections.
    The fixed and logistic strategies respectively omit correction or
    use Stage188's adaptive function perturbation instead.

    Supports exactly two classes, at least two examples of each, at least
    20 rows, 1--64 finite dense numeric features. Arbitrary binary class
    labels are mapped through classes_. No weights, multiclass, missing
    values, categorical encoder, or portable/native export. Trusted
    pickle/joblib persistence is supported.

    Parameters
    ----------
    strategy : {"histogram", "fixed", "logistic"}, default="histogram"
        Histogram correction, fixed structured basis, or logistic
        function perturbation.
    random_state : int, default=0
        Nonnegative deterministic seed.
    """

    def __init__(self, *, strategy="histogram", random_state=0):
        self.strategy = strategy
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, X, y):
        """Select and fit a structured binary logit on the training data."""
        seed = _check_seed(self.random_state)
        if self.strategy not in ("histogram", "fixed", "logistic"):
            raise ValueError("strategy must be 'histogram', 'fixed' or 'logistic'")
        X, y = validate_data(self, X, y, dtype=np.float64, ensure_min_samples=20, copy=True)
        _check_width(X)
        check_classification_targets(y)
        classes = unique_labels(y)
        if len(classes) != 2:
            raise ValueError("CERMAdaptiveClassifier requires exactly two classes")
        target = (y == classes[1]).astype(float)
        if min(target.sum(), len(target) - target.sum()) < 2:
            raise ValueError("Each class needs at least two training observations")
        from ._internal.structured.model187 import AdaptiveBinary
        from ._internal.structured.hist_logit import Hist

        if self.strategy == "histogram":
            engine = Hist(seed, rounds=2, guard=.5, lam=1., wide=True, head="safe")
        else:
            engine = AdaptiveBinary(seed, "adaptive", gram=True, batch=True)
            engine.steps = 0 if self.strategy == "fixed" else 2
        with threadpool_limits(limits=1):
            engine.fit(X, target)
        self.classes_ = classes
        self._engine_ = engine
        self.fit_diagnostics_ = {
            "engine": "structured_binary",
            "loss": "binary_logistic",
            "coefficient_solver": "adaptive_newton",
            "strategy": self.strategy,
            "initial_basis_width": int(engine.nbase),
            "selected_functions": (
                len(engine.hrecs) if self.strategy == "histogram" else len(engine.extra)
            ),
        }
        return self

    def predict_proba(self, X):
        """Return probabilities in classes_ order."""
        check_is_fitted(self, "_engine_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        with threadpool_limits(limits=1):
            return self._engine_.predict_proba(X)

    def predict(self, X):
        """Return labels in the original class encoding."""
        p = self.predict_proba(X)
        return self.classes_[p.argmax(axis=1)]

    def decision_function(self, X):
        """Return log odds of the clipped positive-class probability."""
        p = self.predict_proba(X)
        return np.log(p[:, 1]) - np.log(p[:, 0])
