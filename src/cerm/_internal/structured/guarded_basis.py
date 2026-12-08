"""Experimental loss-adapted multi-output/Huber tensor enrichment.

Keep an independent inner validation partition. Every proposed dictionary
is expressed using existing portable root recipes. No test labels,
changed objective, or new serialization primitives.
"""
import numpy as np
from scipy.linalg import solve_triangular, svd
from .losses import HuberLoss, MultiSquaredLoss
from .linear_algebra import chol, inv
from .growth import lattice
from .fast_initial_stats import matrix
from .shared_basis import SharedBasis
from .generalized_head import fit_head


def conditional_order(A,Z,r,h,pen,base_gradient,limit):
    """Profile the fixed common-curvature quadratic surrogate.

    r is the current negative data-loss derivative, base_gradient
    includes the existing coefficient penalty. Candidate penalty .5.
    Each accepted scalar direction updates the residual cross moments
    and conditional denominators using one Cholesky row.
    """
    AZ=h[:,None]*A
    HZ=h[:,None]*Z
    L=chol(A.T@AZ+np.diag(pen))
    W=solve_triangular(L,AZ.T@Z,lower=True,check_finite=False)
    den=np.maximum(np.einsum("ij,ij->j",Z,HZ)+.5-np.einsum("ij,ij->j",W,W),.5)
    rr=Z.T@r-W.T@solve_triangular(L,base_gradient,lower=True,check_finite=False)
    selected=[]
    rows=np.empty((limit,len(den)))
    available=np.ones(len(den),bool)
    for it in range(limit):
        score=np.sum(rr*rr,axis=1)/den
        score[~available]=-np.inf
        j=int(np.argmax(score))
        if not np.isfinite(score[j]) or score[j]<1e-10:break
        root=np.sqrt(den[j])
        c=Z[:,j]@HZ-W[:,j]@W
        if it:c-=rows[:it,j]@rows[:it]
        c/=root;rows[it]=c
        rr-=c[:,None]*(rr[j]/root)[None,:]
        den=np.maximum(den-c*c,.5)
        available[j]=False;selected.append(j)
    return selected


def tensors(C,r,h,pair_count=8,rank=2):
    R=C[0];n,d=R.shape
    bins=np.minimum((R*5).astype(int),4)
    scores=[]
    for i in range(d):
        for j in range(i+1,d):
            ix=5*bins[:,i]+bins[:,j]
            mass=np.bincount(ix,weights=h,minlength=25)+.5
            G=np.zeros((25,r.shape[1]));np.add.at(G,ix,r)
            scores.append((float(np.sum(G*G/mass[:,None])),i,j))
    out=[]
    for _,i,j in sorted(scores,reverse=True)[:pair_count]:
        for mode,U in enumerate((C[0],C[3])):
            k=5;B=lattice(U[:,i],U[:,j],k)
            b=inv(chol(B.T@(h[:,None]*B)+.75*np.eye(k*k)),B.T@r)
            if not np.any(b):continue
            U0,s,_=svd(b,full_matrices=False,check_finite=False)
            for c,v in zip(U0[:,:rank].T,s[:rank]):
                if v<1e-10:continue
                f=B@c;sd=float(f.std())
                if sd>1e-7:
                    out.append(("tensor",mode,i,j,k,c.copy(),float(f.mean()),sd))
    return out


def penalty(p):
    z=np.full(p,.5);z[0]=1e-6
    return z


def enrich(basis,X,y,loss,A,beta,seed,limit=32):
    g=basis.grammar
    C=g.coords(X)
    ix=np.sort(np.random.default_rng(seed+2091).choice(len(X),min(768,len(X)),replace=False))
    V=tuple(z[ix] for z in C)
    P=A[ix];T=y[ix];f=P@beta
    pen=penalty(P.shape[1])
    if isinstance(loss,MultiSquaredLoss):
        sd=np.std(y,axis=0)
        scale=np.where(sd>1e-12,sd,1.)
        r=(T-f)/scale;B=beta/scale
        h=np.ones(len(ix))
    else:
        r=loss.negative_gradient(T,f)[:,None];B=beta[:,None]
        h=np.maximum((np.abs(T-f)<loss.delta).astype(float),.1)
    # Refit active directions in the common surrogate, retaining the
    # coefficient-penalty gradient on the pilot. Selection uses normalized
    # multi-output residuals only; final fitting uses original targets.
    base_gradient=P.T@r-pen[:,None]*B
    d=g.d
    active=set(g.active)
    pool=[("hinge",j,k) for j in range(d) for k in (.125,.25,.375,.625,.875)]
    pool += [("quad",i,j) for i in range(d) for j in range(i,d)]
    pool=[z for z in pool if z not in active]
    pool+=tensors(V,r,h)
    if not pool:return []
    Z=matrix(V,pool,g.eval)
    ids=conditional_order(P,Z,r,h,pen,base_gradient,min(limit,len(pool)))
    return [pool[j] for j in ids]


def guarded_enrichment(X,y,loss,seed):
    """Return accepted inner-compiled basis and diagnostics, or None.

    Initial research scope is unweighted Huber/multioutput squared
    with moderate feature count. Reject on insufficient heldout gain.
    """
    if not isinstance(loss,(HuberLoss,MultiSquaredLoss)) or len(X)<256 or X.shape[1]>64:
        return None,dict(enrichment="not_applicable")
    order=np.random.default_rng(seed+2092).permutation(len(X))
    cut=int(.8*len(X));a,b=order[:cut],order[cut:]
    basis=SharedBasis(seed)
    A=basis.fit_transform(X[a],y[a])
    B=basis.transform(X[b])
    beta,diag=fit_head(loss,A,y[a],penalty(A.shape[1]))
    if not diag.get("converged",False):
        return None,dict(enrichment="base_not_converged")
    base_loss=loss.pointwise(y[b],B@beta)
    extra=enrich(basis,X[a],y[a],loss,A,beta,seed)
    if not extra:
        return None,dict(enrichment="no_candidates")
    g=basis.grammar
    ca=g.coords(X[a]);cb=g.coords(X[b])
    D=np.column_stack([A,matrix(ca,extra,g.eval)])
    E=np.column_stack([B,matrix(cb,extra,g.eval)])
    z,diag=fit_head(loss,D,y[a],penalty(D.shape[1]))
    gain=base_loss-loss.pointwise(y[b],E@z)
    mean=float(np.mean(gain))
    se=float(np.std(gain,ddof=1)/np.sqrt(len(gain)))
    guard=.5*se+.001*float(np.mean(base_loss))
    diagnostics=dict(enrichment="rejected",extra_candidates=len(extra),
                     validation_gain=mean,validation_guard=guard,
                     inner_rows=len(a),validation_rows=len(b))
    if diag.get("converged",False) and mean>guard:
        g.active+=extra;basis.width_=len(g.active)
        diagnostics["enrichment"]="accepted"
        return basis,diagnostics
    return None,diagnostics
