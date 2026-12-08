"""Exact softmax optimization in a shared feature/class contrast space."""
import numpy as np
from scipy.linalg import solve_triangular, eigh, helmert
from scipy.optimize import minimize
from scipy.special import softmax
from .losses import SoftmaxLoss
from .weights import WeightedLoss
from .linear_algebra import chol, inv
from .preconditioned_head import fit_preconditioned


def fit_contrast_softmax(A,y,pp,start=None,w=None):
    """Exact softmax head with optional warm start and contrast whitening."""
    loss=SoftmaxLoss();obj=loss if w is None else WeightedLoss(loss,w)
    W=A if w is None else w[:,None]*A
    L=chol(.125*(A.T@W)+np.diag(pp))
    T=np.ascontiguousarray(solve_triangular(L,A.T,lower=True,check_finite=False).T)
    Q=solve_triangular(L,np.diag(np.sqrt(pp)),lower=True,check_finite=False)
    M=Q@Q.T
    k=y.shape[1];p=A.shape[1]
    if start is None:
        start=np.zeros((p,k));start[0]=obj.initial_intercept(y)
    else:start=np.asarray(start,float).copy()
    # Optimum has zero class-common component because penalty is positive.
    start-=start.mean(1,keepdims=True)
    # Restrict to the sum-zero subspace with orthonormal Helmert basis.
    U=helmert(k,full=False).T
    pr=softmax(A@start,axis=1)
    mass=np.ones(len(A)) if w is None else w
    K=(np.diag(mass@pr)-(pr.T*mass)@pr)/mass.sum()
    v,V=eigh(U.T@K@U)
    V=U@V
    s=np.clip(np.sqrt(.125/np.maximum(v,.02)),.45,2.5)
    shape=(p,V.shape[1])
    x0=((L.T@start)@V/s).ravel()
    def fun(x):
        C=x.reshape(shape);b=(C*s)@V.T
        f=T@b;mb=M@b
        value=obj.value(y,f)+.5*float(np.sum(b*mb))
        g=-T.T@obj.negative_gradient(y,f)+mb
        return value,((g@V)*s).ravel()
    result=minimize(fun,x0,jac=True,method="L-BFGS-B",
                    options=dict(maxiter=1000,gtol=1e-9,ftol=1e-15,maxls=40,maxcor=20))
    b=np.ascontiguousarray(solve_triangular(L.T,(result.x.reshape(shape)*s)@V.T,lower=False,check_finite=False))
    f=A@b
    gm=float(np.max(np.abs(-A.T@obj.negative_gradient(y,f)+pp[:,None]*b)))
    objective=obj.value(y,f)+.5*float(np.sum(pp[:,None]*b*b))
    if not np.isfinite(gm) or not np.isfinite(objective) or gm>1e-4:
        b,diag=fit_preconditioned(loss,A,y,pp,w)
        diag.update(contrast_fallback=True,trial_iter=int(result.nit))
        return b,diag
    return b,dict(solver="contrast_lbfgs",
                  converged=True,iterations=int(result.nit),gradient_inf=gm,
                  objective=objective)


def softmax_terms(F,Y,w=None):
    """Stable loss and gradient from a single probability computation."""
    shifted=F-F.max(axis=1,keepdims=True)
    E=np.exp(shifted);s=E.sum(axis=1,keepdims=True)
    pr=E/s
    v=np.log(s[:,0])-np.sum(Y*shifted,axis=1)
    r=pr-Y
    if w is not None:v=v*w;r=r*w[:,None]
    return float(v.sum()),r,pr


def fit_newton_softmax(A,Y,pen,start=None,w=None):
    """Exact coupled softmax Newton-PCG; separable curvature is only a preconditioner.

    Work in an orthonormal class-contrast space. Each Newton iteration
    uses the actual all-row softmax Hessian action, including its
    off-diagonal class terms. Never form the (p*K)-square Hessian.
    Accept only a descent step with Armijo decrease, then certify
    convergence against the original objective and gradient.
    """
    n,p=A.shape;k=Y.shape[1]
    if n<256 or p>320 or k>32 or n>50000:
        return fit_contrast_softmax(A,Y,pen,start,w)
    U=helmert(k,full=False).T
    if start is None:
        mean=np.average(Y,axis=0,weights=w)
        start=np.zeros((p,k));start[0]=np.log(np.maximum(mean,1e-8))
    beta=np.asarray(start)@U;mass=np.ones(n) if w is None else w
    work=dict(hvp=0,steps=0,factors=0)
    def evaluate(b):
        F=(A@b)@U.T
        v,r,pr=softmax_terms(F,Y,w)
        return v+.5*float(np.sum(pen[:,None]*b*b)),A.T@(r@U)+pen[:,None]*b,pr
    value,g,P=evaluate(beta)
    for _ in range(40):
        if np.max(np.abs(g@U.T))<3e-5:break
        if not np.isfinite(value) or not np.isfinite(g).all():break
        # Trace of the row class curvature on the contrast subspace:
        # sum diag(U.T J U) = trace(J) = 1-sum(P^2).
        hh=np.maximum((1.-np.sum(P*P,axis=1))/(k-1),1e-12)
        G=A.T@((mass*hh)[:,None]*A)
        K=U.T@(np.diag(mass@P)-(P.T*mass)@P)@U
        try:
            vv,V=eigh(K/max(float(mass@hh),1e-30))
            L=[chol(max(z,.03)*G+np.diag(pen)) for z in vv]
        except (np.linalg.LinAlgError,ValueError):
            break
        work["factors"]+=len(L)
        def pre(z):
            t=z@V
            return np.column_stack([inv(l,t[:,j]) for j,l in enumerate(L)])@V.T
        def action(z):
            q=(A@z)@U.T
            pq=P*(q-np.sum(P*q,axis=1,keepdims=True))
            if w is not None:pq*=w[:,None]
            work["hvp"]+=1
            return A.T@(pq@U)+pen[:,None]*z
        r=-g.copy();d=np.zeros_like(r);s=pre(r);direction=s.copy()
        rr=float(np.sum(r*s))
        target=min(.25,max(.01,np.sqrt(np.linalg.norm(g)/max(1.,np.sqrt(g.size)))*.10))*np.linalg.norm(g)
        for _ in range(60):
            if rr<=0 or not np.isfinite(rr):break
            q=action(direction);den=float(np.sum(direction*q))
            if den<=0 or not np.isfinite(den):break
            t=rr/den;d+=t*direction;r-=t*q
            if np.linalg.norm(r)<=target:break
            z=pre(r);rr1=float(np.sum(r*z))
            if not np.isfinite(rr1) or rr1<=0:break
            direction=z+rr1/rr*direction;rr=rr1
        descent=float(np.sum(g*d))
        if not np.isfinite(descent) or descent>=0:break
        alpha=1.
        for _ in range(24):
            b=beta+alpha*d;v,gg,pr=evaluate(b)
            if np.isfinite(v) and np.isfinite(gg).all() and v<=value+1e-4*alpha*descent:break
            alpha*=.5
        else:break
        beta,value,g,P=b,v,gg,pr
        work["steps"]+=1
    b=np.ascontiguousarray(beta@U.T)
    # Independent full-gradient check in original, not projected, coordinates.
    loss=SoftmaxLoss();obj=loss if w is None else WeightedLoss(loss,w)
    f=A@b
    gm=float(np.max(np.abs(-A.T@obj.negative_gradient(Y,f)+pen[:,None]*b)))
    value=obj.value(Y,f)+.5*float(np.sum(pen[:,None]*b*b))
    if not np.isfinite(value) or not np.isfinite(gm) or gm>1e-4:
        b,diag=fit_contrast_softmax(A,Y,pen,b if np.isfinite(b).all() else start,w)
        diag.update(newton_fallback=True,newton_work=work)
        return b,diag
    return b,dict(solver="contrast_newton_pcg",converged=True,
                  iterations=work["steps"],gradient_inf=gm,objective=value,**work)
