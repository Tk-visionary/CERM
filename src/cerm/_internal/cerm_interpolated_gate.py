"""Research-only training-side selection between ordinary and smooth CERM."""

from __future__ import annotations

import numpy as np
from scipy import linalg
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split
from .cerm_interpolated_regression import InterpolatedStateRegressor


class AdaptiveInterpolatedRegressor(RegressorMixin, BaseEstimator):
    """Conservative numeric-only promotion gate, without external test labels.

    A paired squared-loss margin is a selection heuristic, not a confidence
    guarantee under arbitrary data dependence. Both fitted candidates have
    identical gate-training rows; only the chosen family is refit on all rows.
    """

    def __init__(self,random_state=17,min_relative_improvement=.02,
                 uncertainty_multiplier=1.,min_rows=100,max_order=3,
                 solver="inverse_krylov",kernel_backend="native",native_threads=4,
                 large_solver="lsqr",krylov_steps=48):
        self.random_state = random_state
        self.min_relative_improvement = min_relative_improvement
        self.uncertainty_multiplier = uncertainty_multiplier
        self.min_rows = min_rows
        self.max_order = max_order
        self.solver = solver
        self.kernel_backend = kernel_backend
        self.native_threads = native_threads
        self.large_solver = large_solver
        self.krylov_steps = krylov_steps

    def _baseline(self):
        from ..default_regression import CERMRegressor
        return CERMRegressor(random_state=self.random_state)

    def _interpolated(self):
        return InterpolatedStateRegressor(
            random_state=self.random_state,max_order=self.max_order,
            solver=self.solver,kernel_backend=self.kernel_backend,
            native_threads=self.native_threads,large_solver=self.large_solver,
            krylov_steps=self.krylov_steps)

    def fit(self,X,y):
        X = InterpolatedStateRegressor._input(X)
        y = np.asarray(y,dtype=np.float64)
        if y.shape!=(len(X),) or not len(y) or not np.isfinite(y).all():
            raise ValueError("invalid numeric gate target")
        if (not np.isfinite(self.min_relative_improvement) or
                not 0<=self.min_relative_improvement<1 or
                not np.isfinite(self.uncertainty_multiplier) or
                self.uncertainty_multiplier<0 or self.min_rows<20):
            raise ValueError("invalid promotion gate configuration")
        self.n_features_in_ = X.shape[1]
        self.selected_kind_ = "ordinary"
        self.gate_diagnostics_ = {"decision":"ordinary"}
        if len(y)<self.min_rows or X.shape[1]>12 or np.ptp(y)==0:
            self.gate_diagnostics_["reason"] = "outside_interpolation_budget_or_constant"
            self.model_ = self._baseline().fit(X,y)
            return self
        train,valid = train_test_split(np.arange(len(y)),test_size=.25,
                                       random_state=self.random_state+701)
        ordinary = self._baseline().fit(X[train],y[train])
        baseline_pred = ordinary.predict(X[valid])
        try:
            smooth = self._interpolated().fit(X[train],y[train])
            smooth_pred = smooth.predict(X[valid])
        except linalg.LinAlgError:
            self.gate_diagnostics_["reason"] = "interpolated_solver_failure"
            self.model_ = self._baseline().fit(X,y)
            return self
        if not np.isfinite(smooth_pred).all():
            self.gate_diagnostics_["reason"] = "nonfinite_interpolated_prediction"
            self.model_ = self._baseline().fit(X,y)
            return self
        baseline_loss = (baseline_pred-y[valid])**2
        smooth_loss = (smooth_pred-y[valid])**2
        paired = baseline_loss-smooth_loss
        baseline_rmse = float(np.sqrt(baseline_loss.mean()))
        smooth_rmse = float(np.sqrt(smooth_loss.mean()))
        gain = float(paired.mean())
        se = float(paired.std(ddof=1)/np.sqrt(len(paired))) if len(paired)>1 else np.inf
        relative = (baseline_rmse-smooth_rmse)/max(baseline_rmse,1e-12)
        margin = gain-self.uncertainty_multiplier*se
        promote = bool(relative>self.min_relative_improvement and margin>0)
        self.gate_diagnostics_.update({
            "train_rows":len(train),"validation_rows":len(valid),
            "ordinary_rmse":baseline_rmse,"interpolated_rmse":smooth_rmse,
            "relative_improvement":float(relative),"paired_squared_loss_gain":gain,
            "paired_standard_error":se,"paired_margin":float(margin),
            "reason":"margin_passed" if promote else "margin_not_passed",
        })
        if promote:
            try:
                self.model_ = self._interpolated().fit(X,y)
                self.selected_kind_ = "interpolated"
            except linalg.LinAlgError:
                self.model_ = self._baseline().fit(X,y)
                self.gate_diagnostics_["reason"] = "interpolated_refit_failure"
        else:
            self.model_ = self._baseline().fit(X,y)
        self.gate_diagnostics_["decision"] = self.selected_kind_
        return self

    def predict(self,X):
        X = InterpolatedStateRegressor._input(X)
        if X.shape[1]!=self.n_features_in_:
            raise ValueError("promotion gate feature count mismatch")
        return self.model_.predict(X)
