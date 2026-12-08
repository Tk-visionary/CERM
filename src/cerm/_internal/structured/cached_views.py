"""Residual-independent view statistics compiled once per region."""
import numpy as np
from .discovery import coords_matrix
class Views:
 def __init__(self,C):
  d=C[0].shape[1];self.data=[]
  for mode in ('rank','raw'):
   recs=[(mode,j) for j in range(d)];Z=coords_matrix(C,recs);mu=Z.mean(0);sd=Z.std(0)
   use=np.flatnonzero(sd>1e-7)
   if not len(use):continue
   U=np.clip((Z[:,use]-mu[use])/sd[use],-3.,3.)
   # Compute original per-coordinate quantile binning only once.
   ids=[];den=[]
   for x in U.T:
    q=np.unique(np.quantile(x,np.linspace(0,1,9)));k=np.searchsorted(q[1:-1],x)
    ids.append(k);den.append(np.bincount(k,minlength=8)+5.)
   self.data.append((mode,recs,mu,sd,use,U,ids,den,U.T@U,np.linalg.norm(U,axis=0)))
 def select(self,r):
  out=[];tol=1e-10*max(1.,float(r@r))
  for mode,recs,mu,sd,use,U,ids,den,G,norm in self.data:
   score=[]
   for ix,n in zip(ids,den):
    h=np.bincount(ix,weights=r,minlength=8);score.append(float(np.sum(h*h/n)))
   order=np.argsort(-np.round(np.array(score)/tol),kind='stable')
   keep=[]
   for j in order:
    if any(abs(G[j,k])>.98*norm[j]*norm[k] for k in keep):continue
    keep.append(j)
    if len(keep)>=min(8,len(use)):break
   ix=use[keep]
   out.append((U[:,keep],tuple(recs[j] for j in ix),mu[ix],sd[ix],mode))
  return out
