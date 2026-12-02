"""Distance-only pilot compression and final short-k query.
Selection keeps the exact legacy max64 query. At prediction
only, query k+1 and replay full64 whenever kth membership
is ambiguous. Mathematical equality for strict boundary;
conservative tolerance, not interval arithmetic."""
import numpy as np
from scipy.spatial import cKDTree
from . import metric as M
from . import donor_utils as B

class Donor:
    def __init__(self,G,r,seed,mode,axes,ks=(8,16,32,64)):
        self.G=G;self.mode=mode;self.axes=tuple(axes)
        self.U=G.space(mode,axes,(1.,)*len(axes));self.tree=cKDTree(self.U);self.r=r
        i=np.sort(np.random.default_rng(seed+8401).choice(len(r),min(512,len(r)),replace=False))
        U,inv=B.groups(self.U[i]);kmax=min(max(ks),len(r)-1)
        # All pilot points are donor rows. Dropping one zero-distance
        # entry yields self-excluded distances, including duplicates.
        ds,ix=M.query(self.tree,U,kmax+1)
        ref=ds[:,1:][inv]
        self.caps={k:float(2*np.quantile(ref[:,min(k,ref.shape[1])-1],.95)) for k in ks}
def select(G,r,V,e,seed,candidates,prune=False,gate=True):
    # Use independent implementation of the Stage106 algorithm, no global
    # monkey patch or shared mutable state. Only constructor changed.
    return select_impl(G,r,V,e,seed,candidates,prune,gate)
def final_query(D,U,k):
    n=D.tree.n;k=min(k,n);full=min(64,n)
    if k>=full:return M.query(D.tree,U,full),len(U)
    ds,ix=M.query(D.tree,U,k+1)
    # For strict boundary, the selected set is independent of query cap.
    # Internal ties may reorder summation; compare numerical predictions.
    t=ds[:,k];s=ds[:,k-1];tol=32*np.finfo(float).eps*np.maximum(1.,t)
    amb=t-s<=tol
    d=ds[:,:k].copy();j=ix[:,:k].copy()
    if np.any(amb):
        a,b=M.query(D.tree,U[amb],full)
        d[amb]=a[:,:k];j[amb]=b[:,:k]
    return (d,j),int(amb.sum())
def predict_with_stats(G,r,V,seed,rec):
    if rec is None:return np.zeros(len(V)),dict(unique=0,full64=0,requested=0,returned_slots=0)
    Q=G.transform(V);k=rec['k'];D=Donor(G,r,seed,rec['mode'],rec['axes'],(k,))
    V0=G.space(rec['mode'],rec['axes'],(1.,)*len(rec['axes']),Q)
    U,inv=B.groups(V0);(ds,ix),amb=final_query(D,U,k)
    out=(rec['amp']*M.mean_delta(ds,ix,r,k,rec['lam'],D.caps[k]))[inv]
    full=min(64,D.tree.n);short=min(k+1,D.tree.n)
    slots=len(U)*full if k>=full else len(U)*short+amb*full
    return out,dict(unique=len(U),full64=amb,requested=k,returned_slots=slots,baseline_slots=len(U)*full)
def predict(G,r,V,seed,rec):return predict_with_stats(G,r,V,seed,rec)[0]

from . import basis as R
def select_impl(G,r,V,e,seed,candidates,prune=False,gate=True):
    Q=G.transform(V);best=None;pred=np.zeros(len(e));bestscore=0.;tested=0
    top=float(candidates[0][0]) if candidates else 0.
    allow=not gate or top>.001*max(np.mean(r*r),1e-20)
    chosen=list(candidates[:2])
    if candidates:
        alt=next((z for z in candidates if z[2]==candidates[0][2] and z[1]!=candidates[0][1]),None)
        if alt is not None and alt not in chosen:chosen.append(alt)
    count=dict(original_queries=0,unique_queries=0,actual_queries=0,pruned_spaces=0,spaces=0)
    pen=.001*np.mean(e*e)
    for _,mode,axes,_ in chosen if allow else []:
        D=Donor(G,r,seed,mode,axes);V0=G.space(mode,axes,(1.,)*len(axes),Q)
        U,inv=B.groups(V0);m=len(U);count['original_queries']+=len(V0);count['unique_queries']+=m;count['spaces']+=1
        # First 75% of unique points by validation residual energy.
        # In real arithmetic u<=e^2 and the guarded score is coordinate-monotone.
        # Use explicit full-row optimistic scores and a conservative roundoff
        # margin; not a verified interval-arithmetic implementation.
        if prune and m>=256:
            energy=np.bincount(inv,weights=e*e,minlength=m)
            order=np.argsort(-energy,kind='stable');k=(3*m+3)//4
            a=order[:k];b=order[k:]
            z,recs=B.block(D,U[a]);count['actual_queries']+=len(a)
            q=np.empty((len(z),m));q[:,a]=z
            seen=np.zeros(m,bool);seen[a]=True;mask=seen[inv]
            upper=-np.inf
            # Compute optimistic guarded score in original row order.
            for i in range(len(z)):
                u=e*e;d=q[i,inv[mask]]
                u[mask]=2*e[mask]*d-d*d
                sc=float(u.mean()-.5*u.std()/np.sqrt(len(e))-pen)
                upper=max(upper,sc)
            if upper<bestscore-1e-10*(1+abs(bestscore)+np.mean(e*e)):
                count['pruned_spaces']+=1
                continue
            if len(b):
                z,_=B.block(D,U[b]);q[:,b]=z;count['actual_queries']+=len(b)
        else:
            q,recs=B.block(D,U);count['actual_queries']+=m
        for z,rec in zip(q,recs):
            p=z[inv];s=R.gain(p,e);tested+=1
            if s>bestscore:bestscore=s;pred=p.copy();best=rec
    return best,pred,dict(tested=tested,score=bestscore,allow_donor=bool(allow),top_gain=top,inner_mse=float(np.mean((e-pred)**2)),**count)
