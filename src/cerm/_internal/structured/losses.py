"""Private loss contract for structured scalar and vector heads.

All losses are sums (not means) in raw-score space. The score returned by
newton_terms is the NEGATIVE first derivative; curvature is the diagonal
second derivative before numerical damping. Penalties belong to solvers.
No sample weights, offsets or coupled vector Hessians are implicit here.
Vector loss backends expose exact first derivatives instead.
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


class DifferentiableLoss(Loss, Protocol):
    """Exact negative score gradient, including coupled vector losses."""

    def negative_gradient(self, y: np.ndarray, f: np.ndarray) -> np.ndarray: ...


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


class HuberLoss:
    """Huber loss in original target units; differentiable at the knots."""

    def __init__(self, delta=1.0):
        self.delta = float(delta)
        if not np.isfinite(self.delta) or self.delta <= 0:
            raise ValueError("Huber delta must be finite and positive")

    def pointwise(self, y, f):
        a = np.abs(y-f)
        q = np.minimum(a, self.delta)
        return .5*q*q+self.delta*(a-q)

    def value(self, y, f):
        return float(np.sum(self.pointwise(y, f)))

    def initial_intercept(self, y):
        return float(np.median(y))

    @staticmethod
    def response(f):
        return f

    def negative_gradient(self, y, f):
        return np.clip(y-f, -self.delta, self.delta)


class QuantileLoss:
    """Exact pinball loss; solved by a separate nonsmooth backend."""

    def __init__(self, tau):
        self.tau = float(tau)
        if not 0 < self.tau < 1:
            raise ValueError("Quantile must be in (0,1)")

    def pointwise(self, y, f):
        e = y-f
        return np.maximum(self.tau*e, (self.tau-1)*e)

    def value(self, y, f):
        return float(np.sum(self.pointwise(y, f)))

    def initial_intercept(self, y):
        return float(np.quantile(y, self.tau))

    @staticmethod
    def response(f):
        return f


class TweedieLoss:
    """Half unit deviance, up to target-only constants, log link.

    Power 1 is Poisson; power 2 is Gamma. For 1<p<2 the loss is
    convex in the raw log mean. The caller validates the target domain.
    """

    def __init__(self, power):
        self.power = float(power)
        if not 1 <= self.power <= 2:
            raise ValueError("Tweedie power must be in [1,2]")

    def pointwise(self, y, f):
        p = self.power
        with np.errstate(over="ignore", invalid="ignore"):
            if p == 1:
                return np.exp(f)-y*f
            if p == 2:
                return y*np.exp(-f)+f
            # Drop target-only constants with expm1 to avoid cancellation
            # and huge objective offsets when p approaches 1 or 2.
            return np.expm1((2-p)*f)/(2-p)+y*np.expm1((1-p)*f)/(p-1)

    def value(self, y, f):
        v = float(np.sum(self.pointwise(y, f)))
        return v if np.isfinite(v) else float("inf")

    @staticmethod
    def initial_intercept(y):
        return float(np.log(max(float(np.mean(y)), 1e-8)))

    @staticmethod
    def response(f):
        # Safeguard prediction representability only; never clip the
        # score inside the training objective or its derivatives.
        return np.exp(np.clip(f, -700., 700.))

    def newton_terms(self, y, f):
        p = self.power
        with np.errstate(over="ignore", invalid="ignore"):
            if p == 1:
                mu = np.exp(f)
                return y-mu, mu
            if p == 2:
                z = y*np.exp(-f)
                return z-1, z
            a = np.exp((2-p)*f)
            b = y*np.exp((1-p)*f)
            return b-a, (2-p)*a+(p-1)*b


class SoftmaxLoss:
    """Joint multiclass likelihood, using one-hot targets and full logits."""

    @staticmethod
    def pointwise(y, f):
        from scipy.special import logsumexp
        return logsumexp(f, axis=1)-np.sum(y*f, axis=1)

    def value(self, y, f):
        return float(np.sum(self.pointwise(y, f)))

    @staticmethod
    def initial_intercept(y):
        v = np.log(np.maximum(y.mean(axis=0), 1e-8))
        return v-v.mean()

    @staticmethod
    def response(f):
        from scipy.special import softmax
        return softmax(f, axis=1)

    def negative_gradient(self, y, f):
        return y-self.response(f)


class IndependentLogisticLoss:
    """Sum of Bernoulli losses across multilabel outputs."""

    @staticmethod
    def pointwise(y, f):
        return np.sum(LOGISTIC.pointwise(y, f), axis=1)

    def value(self, y, f):
        return float(np.sum(self.pointwise(y, f)))

    @staticmethod
    def initial_intercept(y):
        p = np.clip(y.mean(axis=0), 1e-5, 1-1e-5)
        return np.log(p/(1-p))

    @staticmethod
    def response(f):
        return LOGISTIC.response(f)

    def negative_gradient(self, y, f):
        return y-self.response(f)


class MultiSquaredLoss:
    """Sum of half squared errors over continuous outputs."""

    @staticmethod
    def pointwise(y, f):
        return np.sum(.5*(y-f)**2, axis=1)

    def value(self, y, f):
        return float(np.sum(self.pointwise(y, f)))

    @staticmethod
    def initial_intercept(y):
        return y.mean(axis=0)

    @staticmethod
    def response(f):
        return f

    @staticmethod
    def negative_gradient(y, f):
        return y-f
