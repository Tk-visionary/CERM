"""Known predictor terms for regression, independent of representation.

Identity losses are translation equivariant. Log-link Tweedie losses
obey D_p(y,s*mu)=s**(2-p)*D_p(y/s,mu). Transform the target and observation
weights before any supervised screening or coefficient fitting, preserving
the coefficient penalty. No learned coefficient or feature is added for
a supplied offset or exposure.
"""
import numpy as np
from .weights import validate_weights


LOG_LINK = ("poisson","gamma","tweedie")


def _vector(value,n,name):
    a = np.asarray(value,dtype=float)
    if a.ndim==0:
        a = np.full(n,float(a))
    elif a.shape==(n,1):
        a = a[:,0]
    if a.shape!=(n,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite scalar or length-n vector")
    return a


def known_term(loss,n,offset=None,exposure=None,*,outputs=None):
    """Return a fixed identity-score shift or log-mean shift.

    outputs is the number of continuous target columns (not quantiles).
    A shared row offset may also be used for multi-output squared loss.
    """
    if exposure is not None and loss!="poisson":
        raise ValueError("exposure is supported only for Poisson regression")
    if offset is None and exposure is None:
        return None
    if offset is None:
        o = np.zeros(n)
    elif outputs is not None and np.asarray(offset).ndim==2 and np.shape(offset)==(n,outputs):
        o = np.asarray(offset,dtype=float)
        if not np.isfinite(o).all():
            raise ValueError("offset must be finite")
    else:
        o = _vector(offset,n,"offset")
    if exposure is not None:
        e = _vector(exposure,n,"exposure")
        if np.any(e<=0):
            raise ValueError("exposure must be strictly positive")
        with np.errstate(over="ignore",invalid="ignore"):
            o = o+np.log(e)
        if not np.isfinite(o).all():
            raise ValueError("combined offset/exposure log scale must be finite")
    if outputs is not None and o.ndim==1:
        o = o[:,None]
    return o


def prepare_regression(loss,y,sample_weight,offset,exposure,power):
    """Exact target/weight transformation up to target-only constants.

    Validate metadata before filtering zero-weight rows. Extreme
    nonrepresentable transformed data are rejected, never clipped.
    """
    y = np.asarray(y,dtype=float)
    if y.ndim==2 and y.shape[1]==1:
        y = y[:,0]
    if y.ndim not in (1,2) or not np.isfinite(y).all():
        raise ValueError("y must be finite scalar or multi-output targets")
    if y.ndim==2 and loss!="squared":
        raise ValueError("Multi-output targets currently require squared loss")
    n = len(y)
    w = validate_weights(sample_weight,n)
    o = known_term(loss,n,offset,exposure,outputs=y.shape[1] if y.ndim==2 else None)
    if loss in LOG_LINK:
        p = 1. if loss=="poisson" else 2. if loss=="gamma" else float(power)
        if not 1<=p<=2:
            raise ValueError("tweedie_power must be in [1, 2]")
        if np.any(y<0) or (p==2 and np.any(y<=0)):
            raise ValueError("Log-link targets must be nonnegative, and strictly positive for Gamma")
        with np.errstate(over="ignore",under="ignore",divide="ignore",invalid="ignore"):
            scale = np.exp(o)
            target = y/scale
            factor = np.power(scale,2-p)
            weights = factor if w is None else w*factor
        if (not np.isfinite(scale).all() or np.any(scale<=0)
                or not np.isfinite(target).all() or np.any((y>0)&(target<=0))
                or not np.isfinite(weights).all()
                or np.any((factor<=0)) or np.any(((w>0) if w is not None else True)&(weights<=0))):
            raise ValueError("offset/exposure produced nonrepresentable transformed target or weight")
        # Check total weight, too. Preserve unit-weight dispatch.
        return target,validate_weights(weights,n)
    with np.errstate(over="ignore",invalid="ignore"):
        target = y-o
    if not np.isfinite(target).all():
        raise ValueError("offset produced non-finite adjusted targets")
    return target,w


def apply_identity(pred,term):
    if term is None:
        return pred
    if pred.ndim==2 and term.ndim==1:
        term = term[:,None]
    with np.errstate(over="ignore",invalid="ignore"):
        out = pred+term
    if not np.isfinite(out).all():
        raise ValueError("offset produced non-finite predictions")
    return out
