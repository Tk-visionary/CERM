"""Native local ridge kernels with bounded batched reference fallback."""
import ctypes as ct
import numpy as np
from .kernels import native_function

ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
iptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')

def local(Z,w,y,ridge):
 Z,w,y=(np.ascontiguousarray(x,dtype=float) for x in (Z,w,y))
 n,k,d=Z.shape;out=np.empty(n)
 fn=native_function('native_local.c','local',[ptr,ptr,ptr,ct.c_int,ct.c_int,ct.c_int,ct.c_double,ptr])
 if fn is not None:
  fn(Z,w,y,n,k,d,ridge,out);return out
 mu=(w[:,None,:]@Z)[:,0,:];T=Z-mu[:,None,:];WT=T*w[:,:,None]
 H=T.transpose(0,2,1)@WT+ridge*np.eye(d)
 ym=np.sum(w*y,axis=1);rhs=WT.transpose(0,2,1)@(y-ym[:,None])[:,:,None]
 c=np.linalg.solve(H,rhs)[:,:,0]
 return ym-np.sum(mu*c,axis=1)

def low_bank(A,B,r,dist,ix,ks):
 A,B,r,dist=(np.ascontiguousarray(x,dtype=float) for x in (A,B,r,dist))
 ix=np.ascontiguousarray(ix,dtype=np.int64);ks=np.ascontiguousarray(ks,dtype=np.int64)
 n,K=ix.shape;mean=np.empty((len(ks),n));linear=np.empty_like(mean)
 fn=native_function('native_local.c','low_bank',[ptr,ptr,ptr,ptr,iptr,ct.c_int,ct.c_int,ct.c_int,iptr,ct.c_int,ptr,ptr])
 if fn is not None:
  fn(A,B,r,dist,ix,n,K,A.shape[1],ks,len(ks),mean,linear);return mean,linear
 for j,k in enumerate(ks):
  for lo in range(0,n,256):
   hi=min(lo+256,n);I=ix[lo:hi,:k];D=dist[lo:hi,:k];h=np.maximum(D[:,-1:],1e-8)
   w=np.exp(-2*(D/h)**2);w/=w.sum(1,keepdims=True);v=r[I]
   mean[j,lo:hi]=np.sum(w*v,axis=1)
   Z=(A[I]-B[lo:hi,None,:])/h[:,:,None]
   linear[j,lo:hi]=local(Z,w,v,.05)
 return mean,linear
