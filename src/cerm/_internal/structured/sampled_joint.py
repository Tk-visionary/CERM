"""Approximate only LOO joint Gram by sampled query rows.
All rows remain donors and enter the plain loss. Fixed geometry.
Full LOO if n <= cap. Unbiased uniform estimate of unregularized
transformed moment sums conditional on frozen geometry.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from .optimizers import solve_mixed_moments
from .regional import chol,inv
from .fast_neighbors import weights
from .joint_smoother import solve as oldsolve

def operator(U,k,kind,ids):
 n,d=U.shape;k=min(k,n-1);V=U[ids]
 if k<3:return csr_matrix((len(ids),n))
 ds,ix=cKDTree(U).query(V,k=k+1,workers=1)
 mask=ix!=ids[:,None];order=np.argsort(~mask,axis=1,kind='stable')[:,:k]
 ds=np.take_along_axis(ds,order,axis=1);ix=np.take_along_axis(ix,order,axis=1)
 vals=np.empty_like(ds)
 for lo in range(0,len(ids),256):
  hi=min(lo+256,len(ids));D=ds[lo:hi];I=ix[lo:hi]
  h=np.maximum(D[:,-1],1e-8);w=np.exp(-2*(D/h[:,None])**2);w/=w.sum(1,keepdims=True)
  if kind=='mean':vals[lo:hi]=w;continue
  Z=(U[I]-V[lo:hi,None,:])/h[:,None,None]
  ridge=.05
  if kind=='quadratic':
   i,j=np.triu_indices(d);Z=np.concatenate([Z,Z[:,:,i]*Z[:,:,j]],axis=2);ridge=.12
  vals[lo:hi]=weights(Z,w,ridge)
 return csr_matrix((vals.ravel(),(np.repeat(np.arange(len(ids)),k),ix.ravel())),shape=(len(ids),n))

def solve(m,A,y,beta,geo,pen,etas,cap=512):
 n=len(y)
 if n<=cap:return oldsolve(m,A,y,beta,geo,pen,etas)
 ids=np.sort(np.random.default_rng(m.random_state+17901).choice(n,cap,replace=False))
 D=A[ids].copy();v=y[ids].copy()
 for key,k,kind,w,U in geo:
  S=operator(U,k,kind,ids);D-=w*(S@A);v-=w*(S@y)
 H=A.T@A;h=A.T@y;G=D.T@D*(n/len(ids));g=D.T@v*(n/len(ids))
 out={0.:beta}
 for a in etas:
  if a:out[a]=solve_mixed_moments(H,h,G,g,pen,a)
 return out
