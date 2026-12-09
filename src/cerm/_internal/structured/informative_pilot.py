"""Finite-pool, residual-aware stratification for structure discovery.

Uniform inner fitting and validation are unchanged. Only the
conditional candidate-moment sketch uses adaptive sampling.
"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import rankdata


def moment_signature(A,C,r,L,seed):
    """Low-dimensional proxies for gradient/curvature contributions.

    Projection, clipping and normalization affect the sampling design
    only. The actual candidate moments retain original values.
    """
    rng=np.random.default_rng(seed)
    n,p=A.shape;k=r.shape[1]
    E=2.*rng.integers(0,2,size=(p,6))-1.
    Q=A@solve_triangular(L.T,E,lower=False,check_finite=False)
    leverage=np.mean(Q*Q,axis=1)
    Q/=np.maximum(np.sqrt(np.mean(Q*Q,axis=0)),1e-12)
    if k>4:
        T=r@((2.*rng.integers(0,2,size=(k,4))-1.)/np.sqrt(k))
    else:T=r.copy()
    T/=np.maximum(np.sqrt(np.mean(T*T,axis=0)),1e-12)
    Q=np.clip(Q,-5.,5.);T=np.clip(T,-5.,5.)
    grad=(Q[:,:,None]*T[:,None,:]).reshape(n,-1)
    R=C[0];cross=(R-R.mean(0)).T@r
    strength=np.sum(cross*cross,axis=1)
    j=np.argsort(-strength,kind="stable")[:min(4,R.shape[1])]
    sig=np.column_stack([Q,T,grad,Q*Q,T*T,R[:,j]])
    scale=np.maximum(sig.std(0),1e-12)
    sig=np.clip((sig-sig.mean(0))/scale,-5.,5.)
    return sig,leverage,strength


def allocate(pop,variance,m):
    """Integer, positive, capped mixture of proportional/Neyman allocation."""
    n=int(pop.sum())
    if not len(pop)<=m<=n:raise ValueError("invalid stratum budget")
    mass=pop*np.sqrt(np.maximum(variance,0.))
    target=m*(.4*pop/n+.6*mass/mass.sum()) if mass.sum()>1e-12 else m*pop/n
    count=np.minimum(pop,np.maximum(1,target.astype(int)))
    while count.sum()<m:
        gap=np.where(count<pop,target-count,-np.inf)
        count[int(np.argmax(gap))]+=1
    while count.sum()>m:
        gap=np.where(count>1,count-target,-np.inf)
        count[int(np.argmax(gap))]-=1
    return count


def partition_moments(signature,cell):
    """Per-cell trace of finite-population covariance (unbiased divisor)."""
    _,ids=np.unique(cell,return_inverse=True)
    pop=np.bincount(ids)
    sums=np.column_stack([np.bincount(ids,weights=v,minlength=len(pop)) for v in signature.T])
    rownorm=np.einsum("ij,ij->i",signature,signature)
    sq=np.bincount(ids,weights=rownorm,minlength=len(pop))
    var=np.maximum(sq-np.einsum("ij,ij->i",sums,sums)/pop,0.)/np.maximum(pop-1,1)
    return ids,pop,var


def sampling_variance(pop,var,count):
    """Exact trace variance of the stratified estimate of the pool mean."""
    n=int(pop.sum())
    return float(np.sum((pop/n)**2*(1-count/pop)*var/count))


def stratified_draw(ids,pop,count,seed,mass):
    """Fixed-size uniform draws within cells; HT weights on a fixed mass."""
    rng=np.random.default_rng(seed);n=len(ids)
    selected=[];weights=[]
    for i,(N,k) in enumerate(zip(pop,count)):
        selected.append(rng.choice(np.flatnonzero(ids==i),k,replace=False))
        weights.append(np.full(k,mass*N/(n*k)))
    ix=np.concatenate(selected);w=np.concatenate(weights);order=np.argsort(ix)
    return ix[order],w[order]


def discovery_sample(A,C,r,L,pairs,seed,method,budget=768):
    """Pick smallest candidate budget meeting the uniform proxy-variance target.

    All scoring and partition selection precede the within-cell draw.
    The guarantee is conditional on this finite pool and proxy, not
    on candidate selection stability or unseen prediction error.
    """
    n=len(A);m=min(n,budget)
    def uniform(**extra):
        ix=np.sort(np.random.default_rng(seed).choice(n,m,replace=False))
        return ix,None,dict(method="uniform",discovery_rows=m,discovery_pool=n,
                            effective_rows=float(m),**extra)
    if method=="shared" or m==n or m<32:return uniform()
    sig,lev,strength=moment_signature(A,C,r,L,seed)
    ref=float((1-m/n)*np.var(sig,axis=0,ddof=1).sum()/m)
    if not np.isfinite(ref) or ref<=1e-20:return uniform(variance_ratio=1.)
    R=C[0];bins=np.minimum((np.clip(R,0.,1.)*5).astype(int),4)
    parts=[(f"pair_{i}_{j}",5*bins[:,i]+bins[:,j]) for _,i,j in pairs[:4]]
    energy=np.einsum("ij,ij->i",r,r)
    s=.75*rankdata(energy,method="average")+.25*rankdata(lev,method="average")
    # Randomized tie ordering is determined before the independent draw.
    rng=np.random.default_rng(seed+1)
    order=np.lexsort((rng.random(n),s))
    q=np.empty(n,int);q[order]=np.minimum(np.arange(n)*8//n,7)
    parts.append(("energy_leverage",q))
    if R.shape[1]:
        j=int(np.argmax(strength))
        parts.append((f"axis_{j}",5*bins[:,j]+np.minimum(q*5//8,4)))
    stats=[(name,*partition_moments(sig,cell)) for name,cell in parts]
    # Search a bounded geometric grid, smallest first. Prefer a
    # substantial variance margin when no row reduction is possible.
    chosen=None
    for size in sorted(set(min(m,max(32,int(np.ceil(m*f)))) for f in (2/3,.75,5/6,11/12,1.))):
        best=None
        for name,ids,pop,var in stats:
            if len(pop)>size:continue
            count=allocate(pop,var,size)
            v=sampling_variance(pop,var,count)
            if best is None or v<best[0]:
                best=(v,name,ids,pop,count)
        if best is not None and best[0]<=ref*(.92 if size==m else 1.):
            chosen=best;break
    if chosen is None:return uniform(variance_ratio=1.,partition="uniform")
    v,name,ids,pop,count=chosen
    ix,w=stratified_draw(ids,pop,count,seed+3,m)
    return ix,w,dict(method="informative",partition=name,variance_ratio=float(v/ref),
                      strata_counts=count.tolist(),strata_population=pop.tolist(),
                      effective_rows=float(w.sum()**2/(w@w)),discovery_rows=len(ix),
                      discovery_pool=n,uniform_budget=m)
