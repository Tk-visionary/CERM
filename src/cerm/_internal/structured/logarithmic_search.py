"""Sparse spline statistics and logarithmic-size structure pilots."""
import math
import numpy as np
from .fused_native import function, P, I, N
from .growth import hats, lattice
from .linear_algebra import chol, inv
from .guarded_basis import penalty
from .fast_initial_stats import matrix


def spline_stats(t,u,r,k):
    """Direct sparse-support moment updates; dense exact fallback."""
    t=np.ascontiguousarray(t,dtype=float)
    r=np.ascontiguousarray(r,dtype=float)
    tensor=u is not None
    u=np.ascontiguousarray(u,dtype=float) if tensor else np.empty(0)
    if not (t.ndim==1 and r.ndim==2 and r.shape[0]==len(t)
            and len(t)>0 and 1<=r.shape[1]<=64 and 2<=k<=17
            and len(t)*r.shape[1]<2**31 and (not tensor or u.shape==t.shape)
            and np.isfinite(t).all() and np.isfinite(u).all()
            and np.isfinite(r).all()):
        raise ValueError("invalid spline moment inputs")
    p=k*k if tensor else k
    fn=function("spline_moments212",[P,P,P,N,N,N,N,P,P])
    if fn is None:
        B=lattice(t,u,k) if tensor else hats(t,k)
        return B.T@B,B.T@r
    G=np.zeros((p,p));H=np.zeros((p,r.shape[1]))
    fn(t,u,r,len(t),k,r.shape[1],int(tensor),G,H)
    return G,H


def spline_normalization(G,c,n):
    """Partition of unity gives mean and centered variance from Gram alone."""
    mu=float(G.sum(0)@c/n)
    z=c-mu
    var=float(z@G@z/n)
    return mu,math.sqrt(max(var,0.))


def native_pair_scores(R,r):
    fn=function("multi_pair_scores212",[I,P,I,N,N,N,N,P])
    if fn is None:return None
    if R.ndim!=2 or r.ndim!=2 or len(R)!=len(r):raise ValueError("invalid pair moment inputs")
    n,d=R.shape
    if not (0<n and 1<=d<=64 and 1<=r.shape[1]<=64 and n*max(d,r.shape[1])<2**31
            and np.isfinite(R).all() and np.isfinite(r).all()):
        raise ValueError("invalid pair moment inputs")
    ii,jj=np.triu_indices(d,1)
    if not len(ii):return []
    pairs=np.ascontiguousarray(np.column_stack([ii,jj]),dtype=np.int32)
    bins=np.ascontiguousarray(np.minimum((np.clip(R,0.,1.)*5).astype(int),4),dtype=np.int32)
    r=np.ascontiguousarray(r,dtype=float)
    score=np.empty(len(pairs))
    fn(bins,r,pairs,n,d,r.shape[1],len(pairs),score)
    return sorted([(float(v),int(i),int(j)) for v,i,j in zip(score,ii,jj)],reverse=True)


def pilot_rows(n):
    m=min(n,max(1024,int(math.ceil(32*math.log2(max(n,2))**2))))
    # Avoid paying a separate final full refit for a pilot without a substantial row reduction.
    return n if m>=.35*n else m


def uniform_pilot(n,m,seed):
    """Floyd's uniform sample without replacement, O(m) expected draws.

    Sorting the output costs O(m log m); no population-size permutation
    or array is allocated. The full-data branch never needs this sampler.
    """
    if not 0<=m<=n:raise ValueError("invalid pilot size")
    j=np.arange(n-m,n,dtype=np.int64)
    draw=np.random.default_rng(seed).integers(0,j+1,dtype=np.int64)
    chosen=set()
    for i,x in zip(j.tolist(),draw.tolist()):
        chosen.add(i if x in chosen else x)
    return np.asarray(sorted(chosen),dtype=np.int64)



def final_moments(basis,X,Y,block=4096,*,renderer=None,ledger=None,pilot_indices=None,raw_renderer=None):
    """Exact fit over all rows, adding only missing moments if supplied."""
    g=basis.grammar;p=len(g.active)
    if ledger is None:
        if pilot_indices is not None:raise ValueError("pilot indices require exact moments")
        G=np.zeros((p,p));H=np.zeros((p,Y.shape[1]))
        batches=((X[lo:lo+block],Y[lo:lo+block]) for lo in range(0,len(X),block))
        counted=0
    else:
        from .moment_ledger import complement_blocks
        if pilot_indices is None or len(pilot_indices)!=ledger.rows:
            raise ValueError("ledger row count mismatch")
        G,H=ledger.start(p,Y.shape[1])
        batches=complement_blocks(X,Y,pilot_indices,block)
        counted=ledger.rows
    for xb,yb in batches:
        if raw_renderer is None:
            C=g.coords(xb)
            A=matrix(C,g.active,g.eval) if renderer is None else renderer(C)
        else:A=raw_renderer(xb)
        G+=A.T@A;H+=A.T@yb;counted+=len(xb)
    if counted!=len(X):raise ValueError("incomplete exact moment ledger")
    beta=np.ascontiguousarray(inv(chol(G+np.diag(penalty(p))),H))
    gm=float(np.max(abs(G@beta-H+penalty(p)[:,None]*beta)))
    return beta,gm,float(np.max(abs(H)))
