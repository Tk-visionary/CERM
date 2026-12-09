"""Stage207 exact design reuse and optional native curvature operations."""
import ctypes as ct
from functools import lru_cache
import os

import numpy as np
from threadpoolctl import threadpool_info

from .kernels import native_function

P=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
N=ct.c_int


def enabled():
    return os.environ.get("CERM_REUSE_207")=="1"


@lru_cache(maxsize=1)
def optimized_blas():
    # Conservative dispatch: a recognized tuned BLAS keeps its own
    # kernels. Unknown BLAS is NOT proved slow; override is opt-in.
    return any(x.get("user_api")=="blas" for x in threadpool_info())


def native_enabled():
    mode=os.environ.get("CERM_CURVATURE_207","auto" if enabled() else "off")
    return mode=="native" or (mode=="auto" and not optimized_blas())


def native_gram(A,w,pen):
    if not native_enabled() or A.size<16384 or A.dtype!=np.float64:
        return None
    fn=native_function("curvature207.cpp","weighted_gram",[P,P,N,N,P])
    if fn is None:return None
    A=np.ascontiguousarray(A);w=np.ascontiguousarray(w,dtype=float)
    H=np.zeros((A.shape[1],A.shape[1]))
    fn(A,w,*A.shape,H)
    H.flat[::len(pen)+1]+=pen
    return H


def native_action(A,w,d,pen):
    if not native_enabled() or A.size<16384 or A.dtype!=np.float64:
        return None
    fn=native_function("curvature207.cpp","hessian_action",[P,P,P,P,N,N,P])
    if fn is None:return None
    out=np.empty(A.shape[1])
    fn(np.ascontiguousarray(A),np.ascontiguousarray(w,dtype=float),
       np.ascontiguousarray(d,dtype=float),np.ascontiguousarray(pen,dtype=float),*A.shape,out)
    return out


def native_pcg(A,w,pen,g,L,limit,rtol):
    if not native_enabled() or A.size<16384 or A.dtype!=np.float64:
        return None
    fn=native_function("curvature207.cpp","full_pcg",[P,P,P,P,P,N,N,N,ct.c_double,P],N)
    if fn is None:return None
    A,w,pen,g,L=(np.ascontiguousarray(x,dtype=float) for x in (A,w,pen,g,L))
    tol=max(1e-11,rtol*np.linalg.norm(g));x=np.empty_like(g)
    it=fn(A,w,pen,g,L,*A.shape,limit,tol,x)
    if it<0:return x,limit,False
    # Recompute a full-row residual to detect recursive-residual drift.
    # Use reference BLAS for this certificate (not the recursive residual).
    err=np.linalg.norm(g-(A.T@(w*(A@x))+pen*x))
    ok=np.isfinite(err) and err<=tol+1e-12*max(1.,np.linalg.norm(g))
    return x,it,bool(ok)


def cached_design(m,X,spec,C):
    """Reassemble selected columns from the disjoint cached inner split."""
    a,b=m.audit["a"],m.audit["b"]
    A,B=m.cached_split
    k=len(m.grammar.active);cols=list(range(k));off=k
    spans={}
    for i,recs in m.snapshot["spec"]:
        spans[i]=(off,off+len(recs));off+=len(recs)
    for i,recs in spec:
        lo,hi=spans[i]
        if hi-lo!=len(recs):
            from .cached import final_design
            return final_design(m,X,spec,C)
        cols.extend(range(lo,hi))
    F=np.empty((len(X),len(cols)))
    if len(cols)==A.shape[1]:
        F[a]=A;F[b]=B
    else:
        F[a]=A[:,cols];F[b]=B[:,cols]
    p=np.ascontiguousarray(F[:,:k])@m.root
    route=m.tree.route(C[0]);j=k
    for i,recs in spec:
        ix=route[i];hi=j+len(recs)
        p[ix]+=F[ix,j:hi]@m.local[i][1];j=hi
    return F,m.center+m.scale*p


def final_preconditioner(A,B,v,c,pen,L):
    """Augment inner curvature by validation rows, for preconditioning only.

    If the inner factor was formed at the same coefficient vector, this
    is the exact full-data Hessian. Otherwise it remains a positive
    definite preconditioner. No loss or gradient is subsampled.
    """
    from .optimizers import hessian
    from .linear_algebra import chol
    from .losses import LOGISTIC
    mode=os.environ.get("CERM_FINAL_REUSE_207","scale" if enabled() else "off")
    if mode=="off" or L is None or A.shape[1]<12 or len(A)<256:
        return None
    if mode=="scale":
        return L*np.sqrt((len(A)+len(B))/len(A))
    if mode=="add":
        _,w=LOGISTIC.newton_terms(v,B@c);w=np.maximum(w,1e-12)
        H=L@L.T+hessian(B,w,np.zeros_like(pen))
        return chol(H)
    return None
