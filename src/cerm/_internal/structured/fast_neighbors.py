"""Same weighted local models, BLAS batched centered moments."""
import numpy as np
from scipy.spatial import cKDTree

def query(A,B,k,brute=False):
 if not brute or A.shape[1]<8 or len(A)<768 or len(B)<64:
  return cKDTree(A).query(B,k=k,workers=1)
 # Distance matrix in cache-sized blocks. Check numerical boundary ties
 # conservatively and use original KDTree for any such query.
 n=len(A);a=np.sum(A*A,axis=1);ds=[];idx=[];tree=None
 for lo in range(0,len(B),128):
  T=B[lo:lo+128];D=np.sum(T*T,axis=1)[:,None]+a[None,:]-2*T@A.T
  count=min(n,k+1);I=np.argpartition(D,count-1,axis=1)[:,:count]
  v=np.take_along_axis(D,I,axis=1);order=np.argsort(v,axis=1,kind='stable')
  I=np.take_along_axis(I,order,axis=1);v=np.take_along_axis(v,order,axis=1)
  # All relevant k boundaries and possible rounding ambiguity.
  bad=np.any(np.diff(v,axis=1)<1e-10*(1+np.maximum(v[:,:-1],0)),axis=1)
  I=I[:,:k].copy()
  dist=np.sqrt(np.sum((A[I]-T[:,None,:])**2,axis=2))
  if bad.any():
   if tree is None:tree=cKDTree(A)
   q,j=tree.query(T[bad],k=k,workers=1);dist[bad]=q;I[bad]=j
  ds.append(dist);idx.append(I)
 return np.concatenate(ds),np.concatenate(idx)

def local(Z,w,y,ridge):
 if Z.shape[2]<=12:
  from .native_local import local as native
  return native(Z,w,y,ridge)
 mu=(w[:,None,:]@Z)[:,0,:]
 T=Z-mu[:,None,:]
 WT=T*w[:,:,None]
 H=T.transpose(0,2,1)@WT
 H+=ridge*np.eye(Z.shape[2])
 ym=np.sum(w*y,axis=1)
 rhs=(WT.transpose(0,2,1)@(y-ym[:,None])[:,:,None])
 c=np.linalg.solve(H,rhs)[:,:,0]
 return ym-np.sum(mu*c,axis=1)

def weights(Z,w,ridge):
 mu=(w[:,None,:]@Z)[:,0,:];T=Z-mu[:,None,:]
 H=T.transpose(0,2,1)@(T*w[:,:,None])+ridge*np.eye(T.shape[2])
 q=np.linalg.solve(H,mu[:,:,None])
 return w*(1-(T@q)[:,:,0])

def predictions(A,B,r,ks=(8,16,32,64),linear=True,quad=True,neighbors=None,brute=False,wanted=None):
 n,d=A.shape;ks=sorted(set(min(k,n) for k in ks if min(k,n)>2))
 if not ks:return {}
 ds,ix=query(A,B,max(ks),brute) if neighbors is None else neighbors
 ans={};cap=3*max(float(r.std()),1e-12)
 if linear and not quad and wanted is None:
  from .neighbors208 import shared_bank
  shared=shared_bank(A,B,r,ds,ix,ks)
  if shared is not None:
   a,b=shared
   for j,k in enumerate(ks):
    ans[(k,'mean')]=np.clip(a[j],-cap,cap);ans[(k,'linear')]=np.clip(b[j],-cap,cap)
   return ans
  from .fused_native import linear_bank
  fused=linear_bank(A,B,r,ds,ix,ks)
  if fused is not None:
   a,b=fused
   for j,k in enumerate(ks):
    ans[(k,'mean')]=np.clip(a[j],-cap,cap);ans[(k,'linear')]=np.clip(b[j],-cap,cap)
   return ans
 if d<=2 and linear and not quad and wanted is None:
  from .native_local import low_bank
  a,b=low_bank(A,B,r,ds,ix,ks)
  for j,k in enumerate(ks):
   ans[(k,'mean')]=np.clip(a[j],-cap,cap);ans[(k,'linear')]=np.clip(b[j],-cap,cap)
  return ans
 for k in ks:
  use=lambda kind: wanted is None or (k,kind) in wanted
  do_lin=linear and use("linear");do_quad=linear and quad and d<=8 and k>=32 and use("quadratic")
  if not (use("mean") or do_lin or do_quad):continue
  vals=np.empty(len(B));lin=np.empty(len(B));pol=np.empty(len(B))
  for lo in range(0,len(B),256):
   hi=min(lo+256,len(B));I=ix[lo:hi,:k];dist=ds[lo:hi,:k]
   h=np.maximum(dist[:,-1],1e-8);w=np.exp(-2*(dist/h[:,None])**2);w/=w.sum(1,keepdims=True)
   y=r[I];vals[lo:hi]=np.sum(w*y,axis=1)
   if not (do_lin or do_quad):continue
   Z=(A[I]-B[lo:hi,None,:])/h[:,None,None]
   if do_lin:lin[lo:hi]=local(Z,w,y,.05)
   if do_quad:
    i,j=np.triu_indices(d);P=Z[:,:,i]*Z[:,:,j]
    pol[lo:hi]=local(np.concatenate([Z,P],axis=2),w,y,.12)
  if use("mean"):ans[(k,'mean')]=np.clip(vals,-cap,cap)
  if do_lin:ans[(k,'linear')]=np.clip(lin,-cap,cap)
  if do_quad:ans[(k,'quadratic')]=np.clip(pol,-cap,cap)
 return ans
