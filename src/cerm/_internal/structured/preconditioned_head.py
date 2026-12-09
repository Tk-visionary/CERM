"""Exact penalized-objective feature-space reparameterization."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from .losses import SoftmaxLoss, IndependentLogisticLoss, HuberLoss
from .weights import WeightedLoss
from .linear_algebra import chol


def fit_preconditioned(loss,A,y,pen,w=None):
    objective=loss if w is None else WeightedLoss(loss,w)
    if not isinstance(loss,(SoftmaxLoss,IndependentLogisticLoss,HuberLoss)):
        raise ValueError("preconditioning is implemented for differentiable reference heads")
    # A single feature-space preconditioner for all output directions.
    # Regularizer transformed exactly; no diagonal approximation of the loss.
    c=.125 if isinstance(loss,SoftmaxLoss) else .25 if isinstance(loss,IndependentLogisticLoss) else 1.
    W=A if w is None else A*w[:,None]
    L=chol(c*(A.T@W)+np.diag(pen))
    T=np.ascontiguousarray(solve_triangular(L,A.T,lower=True,check_finite=False).T)
    Q=solve_triangular(L,np.diag(np.sqrt(pen)),lower=True,check_finite=False)
    M=Q@Q.T
    shape=(A.shape[1],)+y.shape[1:]
    start=np.zeros(shape);start[0]=objective.initial_intercept(y)
    x0=(L.T@start).ravel()
    def fun(x):
        b=x.reshape(shape);f=T@b
        mb=M@b
        return objective.value(y,f)+.5*float(np.sum(b*mb)),(-T.T@objective.negative_gradient(y,f)+mb).ravel()
    result=minimize(fun,x0,jac=True,method="L-BFGS-B",options=dict(maxiter=1000,gtol=1e-9,ftol=1e-15,maxls=40,maxcor=20))
    # Match the canonical row-major portable coefficient layout. Otherwise
    # BLAS can choose a different multiplication path after deserialization.
    b=np.ascontiguousarray(solve_triangular(L.T,result.x.reshape(shape),lower=False,check_finite=False))
    pp=pen if y.ndim==1 else pen[:,None]
    f=A@b;g=-A.T@objective.negative_gradient(y,f)+pp*b
    value=objective.value(y,f)+.5*float(np.sum(pp*b*b))
    gm=float(np.max(abs(g)))
    if not np.isfinite(value) or not np.isfinite(gm) or gm>1e-4:
        from .generalized_head import fit_gradient
        b,diag=fit_gradient(objective,A,y,pen)
        diag.update(whiten_fallback=True,whiten_iterations=int(result.nit),whiten_gradient=gm)
        return b,diag
    return b,dict(solver="whitened_lbfgs",converged=True,iterations=int(result.nit),gradient_inf=gm,objective=value)
