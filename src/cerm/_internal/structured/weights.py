"""Training-only observation weights for structured reference heads."""
import numpy as np
from .losses import (
    BinaryLogisticLoss, HuberLoss, QuantileLoss, TweedieLoss,
    SoftmaxLoss, IndependentLogisticLoss,
)


def validate_weights(sample_weight, n):
    """Return None for exactly unit weights, otherwise a validated vector."""
    if sample_weight is None:
        return None
    w = np.asarray(sample_weight, dtype=float)
    if w.ndim == 0:
        w = np.full(n, float(w))
    if w.shape != (n,) or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("sample_weight must be a finite nonnegative scalar or length-n vector")
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("sample_weight must have finite positive total")
    return None if np.all(w == 1.) else w


def weighted_quantile(y, w, tau):
    """A minimizer of the weighted intercept-only pinball objective."""
    order = np.argsort(y, kind="stable")
    c = np.cumsum(w[order])
    return float(y[order[min(np.searchsorted(c, tau*c[-1]),len(y)-1)]])


class WeightedLoss:
    """Wrap a scalar or vector raw-score loss; regularizer stays unweighted."""

    def __init__(self, loss, w):
        self.loss = loss
        self.w = w

    def pointwise(self, y, f):
        return self.w*self.loss.pointwise(y, f)

    def value(self, y, f):
        v = float(np.sum(self.pointwise(y, f)))
        return v if np.isfinite(v) else float("inf")

    def response(self, f):
        return self.loss.response(f)

    def initial_intercept(self, y):
        if isinstance(self.loss, (HuberLoss, QuantileLoss)):
            return weighted_quantile(y,self.w,getattr(self.loss,"tau",.5))
        mu = np.average(y,axis=0,weights=self.w)
        if isinstance(self.loss,(BinaryLogisticLoss,IndependentLogisticLoss)):
            p = np.clip(mu,1e-5,1-1e-5)
            return np.log(p/(1-p))
        if isinstance(self.loss,SoftmaxLoss):
            v = np.log(np.maximum(mu,1e-8))
            return v-v.mean()
        if isinstance(self.loss,TweedieLoss):
            return float(np.log(max(float(mu),1e-8)))
        return mu

    def newton_terms(self, y, f):
        r,h = self.loss.newton_terms(y,f)
        return self.w*r,self.w*h

    def negative_gradient(self, y, f):
        r = (self.loss.negative_gradient(y,f) if hasattr(self.loss,"negative_gradient")
             else self.loss.newton_terms(y,f)[0])
        return (self.w if r.ndim==1 else self.w[:,None])*r
