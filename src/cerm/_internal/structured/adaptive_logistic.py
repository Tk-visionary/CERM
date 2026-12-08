"""Compatibility adapter for Stage188's loss-independent Newton solver."""
from .losses import LOGISTIC
from .optimizers import fit_coefficients


def fit(A,y,pen,b=None,maxiter=35,pre=None,mode='adaptive',stats=None,state=None,sample=0):
    return fit_coefficients(LOGISTIC,A,y,pen,b,solver="newton",maxiter=maxiter,
                            pre=pre,mode=mode,stats=stats,state=state,sample=sample)
