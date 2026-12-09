"""Reference coefficient backends for the additional structured losses.

Accuracy-first, not tuned for throughput. All heads use the same design
and summed loss plus diagonal ridge. Multi-output squared regression
shares one factorization; coupled Softmax uses exact first derivatives
and L-BFGS rather than a diagonal-Hessian approximation. Quantile uses
ADMM on the original nonsmooth objective, with explicit residual checks.
"""
import os
import warnings
import numpy as np
from scipy.optimize import minimize
from sklearn.exceptions import ConvergenceWarning
from .losses import (
    MultiSquaredLoss, SquaredLoss, BinaryLogisticLoss, TweedieLoss, QuantileLoss,
    HuberLoss, SoftmaxLoss, IndependentLogisticLoss, DifferentiableLoss,
)
from .optimizers import fit_coefficients, solve_moments
from .linear_algebra import chol, inv
from .weights import WeightedLoss, weighted_quantile


def fit_gradient(loss: DifferentiableLoss, A, y, pen, maxiter=1000):
    """Exact gradients for scalar Huber and coupled/vector objectives."""
    shape = (A.shape[1],)+y.shape[1:]
    pp = pen if y.ndim == 1 else pen[:, None]
    start = np.zeros(shape)
    start[0] = loss.initial_intercept(y)

    def fun(flat):
        b = flat.reshape(shape)
        f = A@b
        value = loss.value(y, f)+.5*float(np.sum(pp*b*b))
        grad = -A.T@loss.negative_gradient(y, f)+pp*b
        return value, grad.ravel()

    res = minimize(fun, start.ravel(), jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "gtol": 1e-7, "ftol": 1e-13,
                            "maxls": 40, "maxcor": 20})
    b = res.x.reshape(shape)
    value, grad = fun(res.x)
    if not np.isfinite(value) or not np.isfinite(b).all():
        raise FloatingPointError("Nonfinite coefficient optimization result")
    gm = float(np.max(np.abs(grad)))
    converged = bool(res.success) and gm <= 1e-4
    if not converged:
        warnings.warn("Structured loss optimizer stopped before its gradient tolerance",
                      ConvergenceWarning, stacklevel=2)
    return b, dict(solver="lbfgs", converged=converged,
                   iterations=int(res.nit), gradient_inf=gm, objective=value)


def fit_quantile(A, y, pen, tau, maxiter=6000, gram=None, sample_weight=None):
    """ADMM for min sum pinball(y-A b)+.5 b'Lambda b.

    Split e=y-A b, use the exact asymmetric soft-threshold prox.
    Rebuild the p-by-p factor only when the ADMM penalty changes.
    No smoothing of the quantile loss or n-by-n matrix.
    """
    n, p = A.shape
    G = A.T@A if gram is None else gram
    rho = 1./max(float(np.std(y)), .1)
    rho = float(np.clip(rho, 1e-3, 1e3))
    b = np.zeros(p); b[0] = np.quantile(y, tau) if sample_weight is None else weighted_quantile(y,sample_weight,tau)
    prox_weight = 1. if sample_weight is None else sample_weight
    e = y-A@b
    u = np.zeros(n)
    L = chol(rho*G+np.diag(pen))
    converged = False
    primal = dual = ep = ed = float("inf")
    for it in range(1, maxiter+1):
        b = inv(L, rho*(A.T@(y-e+u)))
        ab = A@b
        old = e
        t = y-ab+u
        e = np.maximum(t-prox_weight*tau/rho, 0.)+np.minimum(t+prox_weight*(1-tau)/rho, 0.)
        r = y-ab-e
        u += r
        primal = float(np.linalg.norm(r))
        dual = float(rho*np.linalg.norm(A.T@(e-old)))
        ep = float(np.sqrt(n)*1e-6+1e-5*max(np.linalg.norm(y-ab),np.linalg.norm(e)))
        ed = float(np.sqrt(p)*1e-6+1e-5*np.linalg.norm(rho*(A.T@u)))
        if primal <= ep and dual <= ed:
            converged = True
            break
        if it % 25 == 0:
            newrho = rho
            if primal > 10*dual:
                newrho = min(2*rho, 1e4)
            elif dual > 10*primal:
                newrho = max(rho/2, 1e-4)
            if newrho != rho:
                u *= rho/newrho
                rho = newrho
                L = chol(rho*G+np.diag(pen))
    if not np.isfinite(b).all():
        raise FloatingPointError("Nonfinite quantile coefficients")
    if not converged:
        warnings.warn("Structured quantile ADMM reached its iteration limit",
                      ConvergenceWarning, stacklevel=2)
    loss = QuantileLoss(tau)
    if sample_weight is not None:
        loss = WeightedLoss(loss,sample_weight)
    return b, dict(solver="pinball_admm", converged=converged, iterations=it,
                   primal_residual=primal, dual_residual=dual,
                   primal_tolerance=ep, dual_tolerance=ed,
                   objective=loss.value(y,A@b)+.5*float((pen*b)@b))


def fit_head(loss, A, y, pen, sample_weight=None):
    """Dispatch by mathematical loss structure, not public estimator."""
    if isinstance(loss, QuantileLoss):
        return fit_quantile(A, y, pen, loss.tau, sample_weight=sample_weight)
    if isinstance(loss, (MultiSquaredLoss,SquaredLoss)):
        WA = A if sample_weight is None else sample_weight[:,None]*A
        b = solve_moments(A.T@WA, WA.T@y, pen)
        pp = pen if y.ndim==1 else pen[:,None]
        g = WA.T@(A@b-y)+pp*b
        return b, dict(solver="shared_quadratic", converged=True,
                       gradient_inf=float(np.max(abs(g))))
    objective = loss if sample_weight is None else WeightedLoss(loss,sample_weight)
    if isinstance(loss, (TweedieLoss,BinaryLogisticLoss)):
        stats = {}
        b = fit_coefficients(objective, A, y, pen, solver="newton", stats=stats,
                             maxiter=100)
        r, _ = objective.newton_terms(y,A@b)
        gm = float(np.max(abs(A.T@r-pen*b)))
        if not np.isfinite(b).all() or not np.isfinite(gm):
            raise FloatingPointError("Nonfinite GLM coefficients or gradient")
        if gm > 1e-5:
            # Robust standard optimizer fallback for difficult GLM fits.
            # The gradient remains the derivative of the exact objective.
            class GradientLoss:
                pointwise = staticmethod(objective.pointwise)
                value = staticmethod(objective.value)
                initial_intercept = staticmethod(objective.initial_intercept)
                response = staticmethod(objective.response)
                negative_gradient = staticmethod(lambda y,f: objective.newton_terms(y,f)[0])
            b, diag = fit_gradient(GradientLoss(), A, y, pen)
            diag["fallback_from"] = "adaptive_newton"
            return b, diag
        return b, dict(solver="adaptive_newton", converged=True,
                       gradient_inf=gm, iterations=stats.get("iterations",0))
    if isinstance(loss, (HuberLoss, SoftmaxLoss, IndependentLogisticLoss)):
        # Keep the original small-sample path and expose the new
        # solver independently of any dictionary changes.
        if os.environ.get("CERM_HEAD_209")=="1" and len(A)>=256:
            from .preconditioned_head import fit_preconditioned
            return fit_preconditioned(loss,A,y,pen,sample_weight)
        return fit_gradient(objective, A, y, pen)
    raise ValueError("Unsupported generalized head")
