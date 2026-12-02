"""Adaptive perturbation regression for finite numeric tabular data."""
from __future__ import annotations

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted, validate_data
from threadpoolctl import threadpool_limits


class CERMAdaptiveRegressor(RegressorMixin, BaseEstimator):
    """Joint additive, hierarchical and projection spline regression.

    This alpha estimator is separate from the historical fused CERMRegressor.
    The default uses the Stage108 research recipe. Optional local_refinement
    enables the Stage116 progressive, disjoint local polynomial field. Both
    select structure on an inner holdout and refit coefficients on all fit rows.

    Supports finite, dense numeric inputs and a single continuous target.
    No categorical encoder, missing values, sample weights, or portable
    program/native-export interface is provided. Use a preprocessing pipeline
    for categorical and missing inputs. Fitted models support trusted pickle/
    joblib serialization. A selected donor retains training residuals and
    its low-dimensional coordinates; it is not a privacy-preserving export.

    Parameters
    ----------
    local_refinement : bool, default=False
        Enable experimental progressive local polynomial refinement.
    max_regions : {16, 64, 256}, default=256
        Maximum number of new local regions when refinement is enabled.
    validation_fraction : float, default=0.2
        Fraction of fit rows reserved for inner structural selection.
    random_state : int, default=0
        Nonnegative deterministic seed for the split and training-only pilots.
    """

    def __init__(
        self, *, local_refinement=False, max_regions=256,
        validation_fraction=0.2, random_state=0,
    ):
        self.local_refinement = local_refinement
        self.max_regions = max_regions
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def fit(self, X, y):
        """Select a function on an inner split and fit the final coefficients."""
        if not isinstance(self.local_refinement, (bool, np.bool_)):
            raise ValueError("local_refinement must be boolean")
        if (not isinstance(self.max_regions, Integral)
                or self.max_regions not in (16, 64, 256)):
            raise ValueError("max_regions must be 16, 64 or 256")
        if (not isinstance(self.validation_fraction, Real)
                or not 0.05 <= self.validation_fraction <= 0.5):
            raise ValueError("validation_fraction must lie in [0.05, 0.5]")
        if (not isinstance(self.random_state, Integral)
                or not 0 <= self.random_state <= 2**32 - 100000):
            raise ValueError("random_state must be a nonnegative integer below 2**32-99999")
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True,
                             ensure_min_samples=5)
        y = np.asarray(y, dtype=np.float64)
        if not np.isfinite(y).all():
            raise ValueError("y must be finite")
        if X.shape[1] > 64:
            raise ValueError("CERMAdaptiveRegressor currently supports at most 64 features")
        seed = int(self.random_state)
        a, b = train_test_split(np.arange(len(X)), test_size=self.validation_fraction,
                                random_state=seed + 97)
        if len(a) < 2 or len(b) < 1:
            raise ValueError("inner split must have at least two training rows")
        from ._internal.perturbation import donor, donor_linear, geometry, model, progressive
        from ._internal.perturbation.fitted import FittedFunction

        # The validated reference uses one BLAS thread; this is a scoped limit,
        # not a process-wide permanent environment setting.
        with threadpool_limits(limits=1):
            G = geometry.Geometry(X[a], seed)
            V = X[b]
            rec, p, r, choices, stats = model.select(G, y[a], V, y[b], seed)
            local = None
            local_stats = {}
            if self.local_refinement:
                dr, dp, linear = donor_linear.donor_select(G, r, V, y[b] - p, seed, choices)
                local, _, _, local_stats = progressive.select(
                    G, y[a], V, y[b], rec, p, r, seed, dr, dp, linear,
                    maximum=int(self.max_regions),
                )
            else:
                dr, _, _ = donor.select(G, r, V, y[b] - p, seed, choices)
            H = geometry.Geometry(X, seed)
            fitted = FittedFunction(H, y, rec, local, dr, seed)
        self._fitted_function_ = fitted
        self.structure_ = rec
        self.donor_structure_ = dr
        self.local_structure_ = local
        self.fit_diagnostics_ = {
            "engine": "adaptive_perturbation",
            "experimental_local_refinement": bool(self.local_refinement),
            "selected_local_regions": 0 if local is None else local["leaves"],
            "selection": stats,
            "local_selection": local_stats,
        }
        return self

    def predict(self, X):
        """Evaluate the fitted function without refitting or target access."""
        check_is_fitted(self, "_fitted_function_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        with threadpool_limits(limits=1):
            return self._fitted_function_.predict(X)
