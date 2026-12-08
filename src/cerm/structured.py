"""Structured adaptive estimators for numeric and categorical tabular data."""
from __future__ import annotations

from numbers import Integral
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets, type_of_target, unique_labels
from sklearn.utils.validation import check_is_fitted, validate_data
from threadpoolctl import threadpool_limits
from ._internal.structured.weights import validate_weights
from ._internal.structured.input_adapter import InputAdapter, categorical_mask
from ._internal.structured.known_predictor import LOG_LINK, known_term, prepare_regression, apply_identity


def _check_seed(seed):
    if not isinstance(seed, Integral) or not 0 <= seed <= 2**32 - 100000:
        raise ValueError("random_state must be a nonnegative integer below 2**32-99999")
    return int(seed)


def _fit_input(estimator, X, y, sample_weight, *, regression=False):
    mask = categorical_mask(X)
    X, y = validate_data(
        estimator, X, y, dtype=None, y_numeric=regression,
        ensure_min_samples=20, copy=True, multi_output=True,
        ensure_all_finite=False,
    )
    w = validate_weights(sample_weight,len(X))
    original = y
    if w is not None:
        keep = w>0
        if keep.sum()<20:
            raise ValueError("At least 20 positive-weight training rows are required")
        X,y,w = X[keep],y[keep],w[keep]
        if np.all(w==1.):
            w=None
    adapter = InputAdapter()
    A = adapter.fit_transform(X,mask)
    adapter.reducer = None
    if A.shape[1]>64:
        from ._internal.structured.highdim import WideReducer, representation_target
        T = representation_target(y,regression,getattr(estimator,"loss",None))
        with threadpool_limits(limits=1):
            adapter.reducer = WideReducer(_check_seed(estimator.random_state)).fit(A,T,w)
            A = adapter.reducer.transform(A)
    adapter.model_width = A.shape[1]
    return A,y,w,adapter,original


def _predict_input(estimator, X, *, return_full=False):
    categorical_mask(X)  # also reject duplicate DataFrame columns
    X = validate_data(estimator,X,reset=False,dtype=None,ensure_all_finite=False)
    adapter = getattr(estimator,"_input_adapter_",None)
    # Older structured alpha pickles have no adapter.
    if adapter is None:
        A = np.asarray(X,dtype=float)
        if not np.isfinite(A).all():
            raise ValueError("Legacy structured models require finite numeric input")
        return (A,A) if return_full else A
    A = adapter.transform(X)
    reducer = getattr(adapter,"reducer",None)
    if reducer is not None:
        with threadpool_limits(limits=1):
            reduced = reducer.transform(A)
        return (reduced,A) if return_full else reduced
    return (A,A) if return_full else A


def _input_diagnostics(estimator, adapter):
    estimator.fit_diagnostics_["adapted_features"] = adapter.width
    estimator.fit_diagnostics_["active_features"] = adapter.model_width
    if adapter.reducer is not None:
        estimator.fit_diagnostics_["wide_screen"] = adapter.reducer.diagnostics()


class CERMStructuredRegressor(RegressorMixin, BaseEstimator):
    """Structured regression, including reference loss and multi-output heads.

    Single-output squared regression retains the Stage182 adaptive regional
    engine. Other losses and squared multi-output regression use the shared
    structured Recipes basis with a reference coefficient optimizer. These
    additional paths prioritize correctness and are not performance-tuned.

    Supports dense numeric and scalar categorical inputs, at least 20
    effective training rows. Wide adapted tables use bounded supervised
    feature screening and optional residual projections. Missing numeric entries
    are imputed from training data. Nonuniform sample weights use the shared
    reference head. Known offsets are supported for all regression losses;
    positive exposure is supported for Poisson. No embedding inputs or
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
        tags.input_tags.allow_nan = True
        return tags

    def fit(self, X, y, sample_weight=None, offset=None, exposure=None):
        """Fit the regression function with optional known predictor terms.

        Offset is additive on the identity or log-link scale. Exposure
        is strictly positive and Poisson-only. These terms are not learned
        features; provide new values at prediction time (default zero
        offset and unit exposure). Squared multi-output also accepts an
        observation-by-output offset matrix.
        """
        seed = _check_seed(self.random_state)
        for name in ("_residual_distribution_","residual_thresholds_","distribution_diagnostics_","_distribution_nonnegative_"):
            self.__dict__.pop(name,None)
        used_offset = offset is not None
        used_exposure = exposure is not None
        if used_offset or used_exposure:
            y,sample_weight = prepare_regression(self.loss,y,sample_weight,offset,
                                                exposure,self.tweedie_power)
        X,y,w,adapter,_ = _fit_input(self,X,y,sample_weight,regression=True)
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
        if self.loss != "squared" or y.ndim == 2 or w is not None:
            result = self._fit_reference(X, y, seed, w)
            self._input_adapter_ = adapter
            _input_diagnostics(self, adapter)
            self._record_known_terms(used_offset,used_exposure,y,w)
            return result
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
        self._input_adapter_ = adapter
        self._constant_ = constant
        self.fit_diagnostics_ = {
            "engine": "structured_stage182",
            "adapted_features": adapter.width,
            "loss": "squared",
            "coefficient_solver": "quadratic_moments",
            "selected_residual_views": 0 if engine is None else len(engine.recipe),
            "timing": {} if engine is None else dict(engine.timing),
        }
        _input_diagnostics(self, adapter)
        self._record_known_terms(used_offset,used_exposure,y,w)
        return self

    def _record_known_terms(self, offset_used, exposure_used, y, w):
        self._n_regression_outputs_ = y.shape[1] if y.ndim==2 else None
        self.fit_diagnostics_.update(offset_used=offset_used,
                                     exposure_used=exposure_used,
                                     effective_sample_weighted=w is not None)

    def _fit_reference(self, X, y, seed, w=None):
        from ._internal.structured.losses import (
            HuberLoss, QuantileLoss, TweedieLoss, MultiSquaredLoss, SQUARED,
        )
        from ._internal.structured.reference_heads import ReferenceHeads

        qs = None
        if self.loss == "squared":
            objective = MultiSquaredLoss() if y.ndim==2 else SQUARED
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
            engine = ReferenceHeads(objective, seed, qs, self.non_crossing).fit(X, y, w)
        self._engine_ = engine
        self._constant_ = None
        self._quantiles_ = qs
        self.fit_diagnostics_ = {
            "engine": "structured_shared_reference",
            "loss": "multi_squared" if self.loss == "squared" and y.ndim==2 else self.loss,
            "coefficient_solver": engine.diagnostics["solver"],
            **engine.diagnostics,
        }
        return self

    def predict(self, X, offset=None, exposure=None):
        """Predict on the response scale with optional new known terms."""
        check_is_fitted(self, "_engine_")
        return self._predict_adapted(_predict_input(self,X),offset,exposure)

    def _predict_adapted(self, A, offset=None, exposure=None):
        loss = self.fit_diagnostics_["loss"]
        outputs = getattr(self,"_n_regression_outputs_",None)
        # Old fitted alpha multi-output pickles predate this attribute.
        if loss=="multi_squared" and outputs is None:
            outputs = self._engine_.beta.shape[1]
        term = known_term(loss,len(A),offset,exposure,outputs=outputs)
        if self._engine_ is None:
            return apply_identity(np.full(len(A),self._constant_),term)
        with threadpool_limits(limits=1):
            if term is not None and loss in LOG_LINK:
                # Apply before inverse link (not to already clipped means).
                return self._engine_.loss.response(apply_identity(self._engine_.raw(A),term))
            return apply_identity(self._engine_.predict(A),term)

    def calibrate_distribution(self, X, y, *, conditional=True, calibration_fraction=0.5,
                               sample_weight=None, weight_mode="reference",
                               offset=None, exposure=None):
        """Learn residual distributions and calibrate prediction intervals.

        Supply held-out rows independent of point-model training. Scalar
        regression and squared multi-output regression are supported,
        not multi-quantile heads. Supply calibration offset/exposure on
        the same response-scale convention as prediction. The reference/conformal split needs at
        least 20 rows per partition. With weight_mode="reference",
        arbitrary sample weights affect only reference distribution
        estimation, not the conformal ranks (including zero-weight rows
        in the conformal partition). With weight_mode="importance",
        supply known source-to-target covariate density ratios here and
        at prediction time. See the coverage assumptions in the docs.
        """
        check_is_fitted(self, "_engine_")
        from ._internal.structured.residual_distribution import ResidualDistribution
        from ._internal.structured.vector_distribution import VectorResidualDistribution, observation_weights
        A,full = _predict_input(self,X,return_full=True)
        f = np.asarray(self._predict_adapted(A,offset,exposure),dtype=float)
        y = np.asarray(y,dtype=float)
        if y.ndim==2 and y.shape[1]==1 and f.ndim==1:
            y = y[:,0]
        if (getattr(self,"_quantiles_",None) is not None or f.ndim not in (1,2)
                or y.shape!=f.shape or not np.isfinite(y).all()):
            raise ValueError("Distribution calibration requires finite scalar or multi-output regression targets, not multi-quantile heads")
        if weight_mode not in ("reference","importance"):
            raise ValueError("weight_mode must be 'reference' or 'importance'")
        if weight_mode=="importance" and sample_weight is None:
            raise ValueError("Importance calibration requires sample_weight density ratios")
        w = None if sample_weight is None else observation_weights(sample_weight,len(y))
        positive = self.fit_diagnostics_["loss"] in ("poisson","gamma","tweedie")
        if positive and np.any(y<0):
            raise ValueError("Log-link calibration requires nonnegative targets")
        # Exact Stage201 scalar path for ordinary and constant reference
        # weights. Old calibrated pickles also retain this behavior.
        scalar = f.ndim==1
        seed = _check_seed(self.random_state)
        # This dispatch may inspect only the reference weights, never
        # the conformal weights. A global constancy check could itself
        # leak calibration-covariate information into the score function.
        uniform_reference = w is None
        if scalar and w is not None and weight_mode=="reference":
            frac = float(calibration_fraction)
            if not 0<frac<1:
                raise ValueError("calibration_fraction must lie in (0, 1)")
            m = int(np.ceil(len(y)*frac))
            if m>=20 and len(y)-m>=20:
                a = np.random.default_rng(seed+20191).permutation(len(y))[:len(y)-m]
                uniform_reference = bool(w[a[0]]>0 and np.all(w[a]==w[a[0]]))
        with threadpool_limits(limits=1):
            if scalar and weight_mode=="reference" and uniform_reference:
                dist = ResidualDistribution(seed,conditional,calibration_fraction).fit(full,f,y)
                diagnostics = dict(dist.diagnostics,outputs=1,weight_mode="reference",
                                   weighted_reference=w is not None,
                                   coverage_assumption="exchangeability")
                thresholds = dist.thresholds.copy()
            else:
                ff = f[:,None] if scalar else f
                yy = y[:,None] if scalar else y
                dist = VectorResidualDistribution(seed,conditional,calibration_fraction,
                                                  weight_mode).fit(full,ff,yy,w)
                diagnostics = dict(dist.diagnostics)
                thresholds = dist.thresholds[0].copy() if scalar else dist.thresholds.copy()
        self._residual_distribution_ = dist
        self.residual_thresholds_ = thresholds
        self.distribution_diagnostics_ = dict(diagnostics,offset_used=offset is not None,
                                              exposure_used=exposure is not None)
        self._distribution_nonnegative_ = positive
        return self

    def _distribution_inputs(self, X, offset=None, exposure=None):
        check_is_fitted(self, "_residual_distribution_")
        A,full = _predict_input(self,X,return_full=True)
        f = self._predict_adapted(A,offset,exposure)
        dist = self._residual_distribution_
        ff = f[:,None] if f.ndim==1 and hasattr(dist,"n_outputs") else f
        return dist,dist.group_ids(full,ff),f

    @staticmethod
    def _distribution_grid(thresholds,k):
        from ._internal.structured.residual_distribution import _levels
        t = np.asarray(thresholds,dtype=float)
        if t.ndim<=1:
            return np.broadcast_to(_levels(t,"thresholds"),(k,max(1,t.size)))
        if t.ndim!=2 or t.shape[0]!=k or not t.shape[1] or not np.isfinite(t).all():
            raise ValueError("thresholds must be a finite shared grid or an output-by-grid matrix")
        return t

    def predict_residual_cdf(self, X, thresholds=None, *, offset=None, exposure=None):
        """Signed residual CDF; shape (n,G) or (n,K,G) for K outputs."""
        from ._internal.structured.residual_distribution import _levels
        dist,g,f = self._distribution_inputs(X,offset,exposure)
        t = self.residual_thresholds_ if thresholds is None else thresholds
        if not hasattr(dist,"n_outputs"):
            return dist.cdf(g,_levels(t,"thresholds"))
        out = dist.cdf(g,self._distribution_grid(t,dist.n_outputs))
        return out[:,0,:] if f.ndim==1 else out

    def predict_survival(self, X, thresholds=None, *, offset=None, exposure=None):
        """Signed residual survival; one minus the residual CDF."""
        return 1.-self.predict_residual_cdf(X,thresholds,offset=offset,exposure=exposure)

    def predict_distribution(self, X, thresholds, *, offset=None, exposure=None):
        """Response marginal CDFs, on a shared or per-output grid."""
        from ._internal.structured.residual_distribution import _levels
        dist,g,f = self._distribution_inputs(X,offset,exposure)
        if not hasattr(dist,"n_outputs"):
            t = _levels(thresholds,"thresholds")
            out = dist.cdf(g,t[None,:]-f[:,None])
            if self._distribution_nonnegative_:
                out[:,t<0] = 0.
            return out
        ff = f[:,None] if f.ndim==1 else f
        t = self._distribution_grid(thresholds,dist.n_outputs)
        out = dist.cdf(g,t[None,:,:]-ff[:,:,None])
        if self._distribution_nonnegative_:
            out = np.where(t[None,:,:]<0,0.,out)
        return out[:,0,:] if f.ndim==1 else out

    def predict_quantiles(self, X, quantiles=(0.1,0.5,0.9), *, offset=None, exposure=None):
        """Empirical response marginal quantiles, in requested level order."""
        dist,g,f = self._distribution_inputs(X,offset,exposure)
        if hasattr(dist,"n_outputs"):
            ff = f[:,None] if f.ndim==1 else f
            p = ff[:,:,None]+dist.quantiles(g,quantiles)
            if f.ndim==1:
                p = p[:,0,:]
        else:
            p = f[:,None]+dist.quantiles(g,quantiles)
        return np.maximum(p,0.) if self._distribution_nonnegative_ else p

    def predict_interval(self, X, coverage=0.9, *, simultaneous=False, test_weight=None,
                         offset=None, exposure=None):
        """Prediction intervals, shape (n,2) or (n,K,2).

        Default coverage is marginal for each output. simultaneous=True
        calibrates the maximum score across outputs, giving a joint
        rectangular prediction region. Importance mode requires positive
        per-query density ratios in test_weight (same units as calibration).
        Unattainable conformal ranks yield unbounded endpoints.
        """
        dist,g,f = self._distribution_inputs(X,offset,exposure)
        if hasattr(dist,"n_outputs"):
            ff = f[:,None] if f.ndim==1 else f
            p = ff[:,:,None]+dist.interval(g,coverage,simultaneous=simultaneous,
                                           test_weight=test_weight)
            if f.ndim==1:
                p = p[:,0,:]
        else:
            if test_weight is not None:
                raise ValueError("test_weight is only used with importance calibration")
            p = f[:,None]+dist.interval(g,coverage)
        return np.maximum(p,0.) if self._distribution_nonnegative_ else p

    def score(self, X, y, sample_weight=None, *, offset=None, exposure=None):
        """R2, or negative mean pinball loss for multi-quantile regression."""
        check_is_fitted(self, "_engine_")
        if getattr(self, "_quantiles_", None) is None:
            if offset is None and exposure is None:
                return super().score(X, y, sample_weight=sample_weight)
            from sklearn.metrics import r2_score
            return r2_score(y,self.predict(X,offset,exposure),sample_weight=sample_weight)
        from sklearn.metrics import mean_pinball_loss
        p = self.predict(X,offset,exposure)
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

    Dense numeric/categorical X, at least 20 effective training rows.
    Wide adapted tables use bounded supervised screening. Binary needs
    at least two observations per class. Multilabel accepts a dense
    two-dimensional 0/1 indicator matrix, including constant labels.
    Nonuniform weights use the shared reference head. Missing values and
    scalar categories are adapted from training data. Trusted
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
        tags.input_tags.allow_nan = True
        return tags

    def fit(self, X, y, sample_weight=None):
        """Select and fit a structured classification head."""
        seed = _check_seed(self.random_state)
        if self.strategy not in ("histogram", "fixed", "logistic"):
            raise ValueError("strategy must be 'histogram', 'fixed' or 'logistic'")
        X,y,w,adapter,original = _fit_input(self,X,y,sample_weight)
        check_classification_targets(original)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        check_classification_targets(y)
        kind = type_of_target(y)
        if y.ndim == 2:
            if kind != "multilabel-indicator" or not np.isin(y, (0, 1)).all():
                raise ValueError("Expected dense 0/1 multilabel indicators")
            if not np.isin(original,(0,1)).all():
                raise ValueError("Expected dense 0/1 multilabel indicators")
            result = self._fit_vector(X, y.astype(float), np.arange(y.shape[1]), seed, "multilabel", w)
            self._input_adapter_ = adapter
            _input_diagnostics(self, adapter)
            return result
        if kind not in ("binary", "multiclass"):
            raise ValueError("Expected binary or multiclass labels")
        classes = unique_labels(y)
        if len(classes) < 2:
            raise ValueError("CERMAdaptiveClassifier requires at least two classes")
        if len(unique_labels(np.asarray(original).reshape(-1)))!=len(classes):
            raise ValueError("Every class requires positive total sample weight")
        if len(classes) > 2:
            target = np.zeros((len(y), len(classes)))
            target[np.arange(len(y)), np.searchsorted(classes,y)] = 1.
            result = self._fit_vector(X, target, classes, seed, "multiclass", w)
            self._input_adapter_ = adapter
            _input_diagnostics(self, adapter)
            return result
        target = (y == classes[1]).astype(float)
        if w is not None:
            result = self._fit_vector(X, target, classes, seed, "binary_reference", w)
            self._input_adapter_ = adapter
            _input_diagnostics(self, adapter)
            return result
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
        self._input_adapter_ = adapter
        self.fit_diagnostics_ = {
            "engine": "structured_binary",
            "adapted_features": adapter.width,
            "loss": "binary_logistic",
            "coefficient_solver": "adaptive_newton",
            "strategy": self.strategy,
            "initial_basis_width": int(engine.nbase),
            "selected_functions": (
                len(engine.hrecs) if self.strategy == "histogram" else len(engine.extra)
            ),
        }
        _input_diagnostics(self, adapter)
        return self

    def _fit_vector(self, X, target, classes, seed, task, w=None):
        from ._internal.structured.losses import SoftmaxLoss, IndependentLogisticLoss, LOGISTIC
        from ._internal.structured.reference_heads import ReferenceHeads
        objective = (SoftmaxLoss() if task == "multiclass" else LOGISTIC
                     if task == "binary_reference" else IndependentLogisticLoss())
        with threadpool_limits(limits=1):
            engine = ReferenceHeads(objective, seed).fit(X, target, w)
        self.classes_ = classes
        self._task_ = task
        self._engine_ = engine
        self.fit_diagnostics_ = {
            "engine": "structured_shared_reference",
            "strategy": "shared_basis",
            "requested_binary_strategy": self.strategy,
            "loss": ("softmax" if task == "multiclass" else "binary_logistic"
                     if task == "binary_reference" else "multilabel_logistic"),
            "coefficient_solver": engine.diagnostics["solver"],
            **engine.diagnostics,
        }
        return self

    def predict_proba(self, X):
        """Class probabilities, or positive probability per multilabel column."""
        check_is_fitted(self, "_engine_")
        X = _predict_input(self,X)
        task = getattr(self, "_task_", "binary")
        with threadpool_limits(limits=1):
            if task == "binary":
                return self._engine_.predict_proba(X)
            p = self._engine_.predict(X)
            if task == "binary_reference":
                p = np.clip(p,1e-7,1-1e-7)
                return np.column_stack([1-p,p])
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
            X = _predict_input(self,X)
            with threadpool_limits(limits=1):
                return self._engine_.raw(X)
        p = self.predict_proba(X)
        if task == "multilabel":
            return np.log(p)-np.log1p(-p)
        return np.log(p[:, 1]) - np.log(p[:, 0])



class CERMRegressor(CERMStructuredRegressor):
    """Default CERM regressor using the structured adaptive engine."""


class CERMClassifier(CERMAdaptiveClassifier):
    """Default CERM classifier using the structured adaptive engine."""
