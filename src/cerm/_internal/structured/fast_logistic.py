"""Compatibility adapters for the original Stage184 logistic API."""
from .losses import LOGISTIC
from .optimizers import hessian,pcg,extend,fit_coefficients


def fit(A,y,pen,b=None,maxiter=35,pre=None,mode='syrk',stats=None):
    return fit_coefficients(LOGISTIC,A,y,pen,b,solver="direct",maxiter=maxiter,
                            pre=pre,mode=mode,stats=stats)
