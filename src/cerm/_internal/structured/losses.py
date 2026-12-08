"""Private loss contract for structured scalar heads.

All losses are sums (not means) in raw-score space. The score returned by
newton_terms is the NEGATIVE first derivative; curvature is the diagonal
second derivative before numerical damping. Penalties belong to solvers.
No sample weights, offsets or coupled vector Hessians are implicit here.
"""
from typing import Protocol
import numpy as np
from scipy.special import expit


class Loss(Protocol):
    """Raw-score loss contract, including future vector or nonsmooth heads.

    pointwise returns one loss per observation. f may be a vector of scalar
    scores or an observation-by-output matrix for a future vector backend.
    initial_intercept returns a scalar or output vector. response maps raw
    scores into the prediction domain. This base does not require Hessians.
    """

    def pointwise(self, y: np.ndarray, f: np.ndarray) -> np.ndarray: ...
    def value(self, y: np.ndarray, f: np.ndarray) -> float: ...
    def initial_intercept(self, y: np.ndarray) -> float | np.ndarray: ...
    def response(self, f: np.ndarray) -> np.ndarray: ...


class SmoothScalarLoss(Loss, Protocol):
    """Separable convex differentiable scalar loss with diagonal curvature."""

    def initial_intercept(self, y: np.ndarray) -> float: ...
    def newton_terms(self, y: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


class SquaredLoss:
    """Half squared error, matching the existing ridge penalty convention."""

    @staticmethod
    def pointwise(y, f):
        return .5 * (y - f)**2

    def value(self, y, f):
        return float(np.sum(self.pointwise(y, f)))

    @staticmethod
    def initial_intercept(y):
        return float(np.mean(y))

    @staticmethod
    def response(f):
        return f

    @staticmethod
    def newton_terms(y, f):
        return y - f, np.ones_like(f)


class BinaryLogisticLoss:
    """Bernoulli negative log likelihood in raw logit space."""

    @staticmethod
    def pointwise(y, f):
        return np.logaddexp(0., f) - y*f

    def value(self, y, f):
        return float(np.sum(self.pointwise(y, f)))

    @staticmethod
    def initial_intercept(y):
        p = np.clip(y.mean(), 1e-5, 1-1e-5)
        return np.log(p/(1-p))

    @staticmethod
    def response(f):
        return expit(f)

    @staticmethod
    def newton_terms(y, f):
        p = expit(f)
        # Stable even for large positive logits. Floor in the solver,
        # not in the mathematical loss.
        return y-p, p*expit(-f)

    @staticmethod
    def histogram_terms(y, f):
        """Preserve Stage191's original bin-accumulation arithmetic."""
        p = expit(f)
        return y-p, p*(1-p)


SQUARED = SquaredLoss()
LOGISTIC = BinaryLogisticLoss()
