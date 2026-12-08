"""Structured adaptive estimators for finite numeric tabular data."""
from __future__ import annotations

from numbers import Integral
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets, type_of_target, unique_labels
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
    """Structured regression, including reference loss and multi-output heads.

    Single-output squared regression retains the Stage182 adaptive regional
    engine. Other losses and squared multi-output regression use the shared
    structured Recipes basis with a reference coefficient optimizer. These
    additional paths prioritize correctness and are not performance-tuned.

    Supports finite dense numeric X, 1--64 features, at least 20 rows.
    No sample weights, offsets, exposures, native categorical handling or
    portable export. Trusted pickle/joblib persistence only.

    Parameters
    ----------
    random_state : int, default=0
        Nonnegative deterministic seed.
    loss : {"squared", "huber", "quantile", "multi_quantile", "poisson",
            "gamma", "tweedie"}, default="squared"
        Loss for the head. Multi-output targets are supported for squared
        loss; multi-quantile uses one scalar target and several quantiles.
    huber_delta : float, default=1.0
        Huber transition in the original target's units, not scaled epsilon.
    quantile : float, default=0.5
        Quantile for single-quantile regression.
    quantiles : sequence of float or None, default=None
        Multi-quantile levels, sorted in increasing order. None means
        (0.1, 0.5, 0.9).
    non_crossing : {"cumulative_max", "none"}, default="cumulative_max"
        Optional cumulative-maximum correction at multi-quantile prediction.
    tweedie_power : float, default=1.5
        Tweedie power in [1, 2], inclusive of Poisson and Gamma.
    """

    def __init__(
        self, *, random_state=0, loss="squared", huber_delta=1.0,
        quantile=0.5, quantiles=None, non_crossing="cumulative_max",
        tweedie_power=1.5,
    ):
        self.random_state = random_state
        self.loss = loss
        self.huber_delta = huber_delta
        self.quantile = quantile
        self.quantiles = quantiles
        self.non_crossing = non_crossing
        self.tweedie_power = tweedie_power

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        return tags

    def fit(self, X, y):
        """Compile the selected representation and refit its coefficients."""
        seed = _check_seed(self.random_state)
        X, y = validate_data(
            self, X, y, dtype=np.float64, y_numeric=True, ensure_min_samples=20,
            copy=True, multi_output=True
        )
        _check_width(X)
        y = np.asarray(y, dtype=np.float64).copy()
        if not np.isfinite(y).all():
            raise ValueError("y must be finite")
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if self.loss not in ("squared", "huber", "quantile", "multi_quantile",
                             "poisson", "gamma", "tweedie"):
            raise ValueError("Unknown structured regression loss")
        if y.ndim == 2 and self.loss != "squared":
            raise ValueError("Multi-output targets currently require squared loss")
        if self.loss != "squared" or y.ndim == 2:
            return self._fit_reference(X, y, seed)
        self._quantiles_ = None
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

    def _fit_reference(self, X, y, seed):
        from ._internal.structured.losses import (
            HuberLoss, QuantileLoss, TweedieLoss, MultiSquaredLoss,
        )
        from ._internal.structured.reference_heads import ReferenceHeads

        qs = None
        if self.loss == "squared":
            objective = MultiSquaredLoss()
        elif self.loss == "huber":
            delta = float(self.huber_delta)
            if not np.isfinite(delta) or delta <= 0:
                raise ValueError("huber_delta must be finite and positive")
            objective = HuberLoss(delta)
        elif self.loss in ("quantile", "multi_quantile"):
            if self.loss == "quantile":
                tau = float(self.quantile)
                if not 0 < tau < 1:
                    raise ValueError("quantile must be in (0, 1)")
                objective = QuantileLoss(tau)
            else:
                qs = np.asarray((.1, .5, .9) if self.quantiles is None else
                                self.quantiles, dtype=float)
                if (qs.ndim != 1 or len(qs) == 0 or
                    not np.all((qs > 0) & (qs < 1)) or len(np.unique(qs)) != len(qs)):
                    raise ValueError("quantiles must be a nonempty sequence of distinct levels in (0, 1)")
                qs = np.sort(qs)
                if self.non_crossing not in ("cumulative_max", "none"):
                    raise ValueError("Unknown non_crossing mode")
                objective = QuantileLoss(float(qs[0]))
        else:
            power = 1. if self.loss == "poisson" else 2. if self.loss == "gamma" else float(self.tweedie_power)
            if not 1 <= power <= 2:
                raise ValueError("tweedie_power must be in [1, 2]")
            if np.any(y < 0) or (power == 2 and np.any(y <= 0)):
                raise ValueError("Log-link targets must be nonnegative, and strictly positive for Gamma")
            objective = TweedieLoss(power)

        with threadpool_limits(limits=1):
            engine = ReferenceHeads(objective, seed, qs, self.non_crossing).fit(X, y)
        self._engine_ = engine
        self._constant_ = None
        self._quantiles_ = qs
        self.fit_diagnostics_ = {
            "engine": "structured_shared_reference",
            "loss": "multi_squared" if self.loss == "squared" else self.loss,
            "coefficient_solver": engine.diagnostics["solver"],
            **engine.diagnostics,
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

    def score(self, X, y, sample_weight=None):
        """R2, or negative mean pinball loss for multi-quantile regression."""
        check_is_fitted(self, "_engine_")
        if getattr(self, "_quantiles_", None) is None:
            return super().score(X, y, sample_weight=sample_weight)
        from sklearn.metrics import mean_pinball_loss
        p = self.predict(X)
        return -float(np.mean([
            mean_pinball_loss(y, p[:,j], alpha=tau, sample_weight=sample_weight)
            for j,tau in enumerate(self._quantiles_)
        ]))


class CERMAdaptiveClassifier(ClassifierMixin, BaseEstimator):
    """Structured classifier for binary, multiclass and multilabel targets.

    Binary labels retain the Stage186/188/191 pipeline. Multiclass and
    multilabel indicators use a shared structured basis and reference
    joint coefficient optimizer (Softmax or independent Bernoulli loss).
    The binary strategy option does not change the vector reference route.
    Those new routes are functional prototypes, not optimized equivalents.

    Finite dense numeric X, 1--64 features, at least 20 rows. Binary needs
    at least two observations per class. Multilabel accepts a dense
    two-dimensional 0/1 indicator matrix, including constant labels.
    No sample weights, missing values or categorical encoding. Trusted
    pickle/joblib only; no portable/native export.

    Parameters
    ----------
    strategy : {"histogram", "fixed", "logistic"}, default="histogram"
        Binary correction strategy. Multiclass/multilabel always use the
        shared reference basis, reported in fit_diagnostics_.
    random_state : int, default=0
        Nonnegative deterministic seed.
    """

    def __init__(self, *, strategy="histogram", random_state=0):
        self.strategy = strategy
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = True
        tags.classifier_tags.multi_label = True
        tags.target_tags.multi_output = True
        return tags

    def fit(self, X, y):
        """Select and fit a structured classification head."""
        seed = _check_seed(self.random_state)
        if self.strategy not in ("histogram", "fixed", "logistic"):
            raise ValueError("strategy must be 'histogram', 'fixed' or 'logistic'")
        X, y = validate_data(self, X, y, dtype=np.float64, ensure_min_samples=20,
                             copy=True, multi_output=True)
        _check_width(X)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        check_classification_targets(y)
        kind = type_of_target(y)
        if y.ndim == 2:
            if kind != "multilabel-indicator" or not np.isin(y, (0, 1)).all():
                raise ValueError("Expected dense 0/1 multilabel indicators")
            return self._fit_vector(X, y.astype(float), np.arange(y.shape[1]), seed, "multilabel")
        if kind not in ("binary", "multiclass"):
            raise ValueError("Expected binary or multiclass labels")
        classes = unique_labels(y)
        if len(classes) < 2:
            raise ValueError("CERMAdaptiveClassifier requires at least two classes")
        if len(classes) > 2:
            target = np.zeros((len(y), len(classes)))
            target[np.arange(len(y)), np.searchsorted(classes,y)] = 1.
            return self._fit_vector(X, target, classes, seed, "multiclass")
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
        self._task_ = "binary"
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

    def _fit_vector(self, X, target, classes, seed, task):
        from ._internal.structured.losses import SoftmaxLoss, IndependentLogisticLoss
        from ._internal.structured.reference_heads import ReferenceHeads
        objective = SoftmaxLoss() if task == "multiclass" else IndependentLogisticLoss()
        with threadpool_limits(limits=1):
            engine = ReferenceHeads(objective, seed).fit(X, target)
        self.classes_ = classes
        self._task_ = task
        self._engine_ = engine
        self.fit_diagnostics_ = {
            "engine": "structured_shared_reference",
            "strategy": "shared_basis",
            "requested_binary_strategy": self.strategy,
            "loss": "softmax" if task == "multiclass" else "multilabel_logistic",
            "coefficient_solver": engine.diagnostics["solver"],
            **engine.diagnostics,
        }
        return self

    def predict_proba(self, X):
        """Class probabilities, or positive probability per multilabel column."""
        check_is_fitted(self, "_engine_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        task = getattr(self, "_task_", "binary")
        with threadpool_limits(limits=1):
            if task == "binary":
                return self._engine_.predict_proba(X)
            p = self._engine_.predict(X)
            if task == "multilabel":
                return np.clip(p, 1e-7, 1-1e-7)
            return p

    def predict(self, X):
        """Return original class labels or binary multilabel indicators."""
        p = self.predict_proba(X)
        if getattr(self, "_task_", "binary") == "multilabel":
            return (p >= .5).astype(int)
        return self.classes_[p.argmax(axis=1)]

    def decision_function(self, X):
        """Binary/multilabel log odds or multiclass raw logits."""
        check_is_fitted(self, "_engine_")
        task = getattr(self, "_task_", "binary")
        if task == "multiclass":
            X = validate_data(self, X, reset=False, dtype=np.float64)
            with threadpool_limits(limits=1):
                return self._engine_.raw(X)
        p = self.predict_proba(X)
        if task == "multilabel":
            return np.log(p)-np.log1p(-p)
        return np.log(p[:, 1]) - np.log(p[:, 0])
