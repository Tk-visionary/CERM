"""Bounded-pilot grouped statistics and batched primitive matrix assembly."""
import numpy as np

def pairs(R,r):
 n,d=R.shape;ii,jj=np.triu_indices(d,1)
 if d>=8:
  from .fused_native import hist_moments
  axes=list(zip(ii.tolist(),jj.tolist()))
  fused=hist_moments(R,r,np.ones(n),5,axes)
  if fused is not None:
   h,c=fused;g=np.sum(h*h/(c+3.),axis=1)
   return [(float(x),int(a),int(b)) for x,a,b in zip(g,ii,jj)]
 bins=np.minimum((R*5).astype(int),4);out=[]
 for lo in range(0,len(ii),64):
  i,j=ii[lo:lo+64],jj[lo:lo+64];m=len(i)
  ids=(5*bins[:,i]+bins[:,j]+25*np.arange(m)[None,:]).ravel()
  h=np.bincount(ids,weights=np.repeat(r,m),minlength=25*m).reshape(m,25)
  c=np.bincount(ids,minlength=25*m).reshape(m,25)
  g=np.sum(h*h/(c+3.),axis=1)
  out.extend((float(x),int(a),int(b)) for x,a,b in zip(g,i,j))
 return out

def matrix(C,recs,eval_rec):
 from .fused_native import primitive_matrix
 fused=primitive_matrix(C,recs,eval_rec)
 if fused is not None:return fused
 n=len(C[0]);m=len(recs);Z=np.empty((n,m));groups={}
 for j,r in enumerate(recs):groups.setdefault(r[0],[]).append((j,r))
 for typ,g in groups.items():
  ids=[j for j,r in g];rr=[r for j,r in g]
  if typ in ('raw','rank'):
   Z[:,ids]=C[2 if typ=='raw' else 1][:,[r[1] for r in rr]]
  elif typ in ('quad','rawquad'):
   U=C[2 if typ=='rawquad' else 1];i=[r[1] for r in rr];j=[r[2] for r in rr]
   for k in range(0,len(i),128):
    Z[:,ids[k:k+128]]=U[:,i[k:k+128]]*U[:,j[k:k+128]]
  elif typ in ('hinge','rawhinge'):
   U=C[0 if typ=='hinge' else 2];Z[:,ids]=np.maximum(U[:,[r[1] for r in rr]]-np.array([r[2] for r in rr]),0.)
  elif typ=='one':Z[:,ids]=1.
  else:
   for j,r in g:Z[:,j]=eval_rec(C,r)
 return Z

def splitmom(R,E,Q,candidates):
 import ctypes as ct
 from pathlib import Path
 from .kernels import native_function
 ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
 iptr=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
 fn=native_function('split_moments.c','splitmom',[ptr,ptr,ptr,ptr,iptr,ct.c_int,ct.c_int,ct.c_int,ptr,ptr])
 R,E,Q=(np.ascontiguousarray(x,dtype=float) for x in (R,E,Q))
 n,d=R.shape;q=E.shape[1];axes=np.array([j for j,z in candidates],dtype=np.int32);cuts=np.array([z for j,z in candidates])
 off=np.r_[0,np.cumsum(np.bincount(axes,minlength=d))].astype(np.int32)
 L=np.zeros((len(cuts),q));V=np.zeros_like(L)
 if fn is not None:fn(R,E,Q,cuts,off,n,d,q,L,V)
 else:
  B=np.asarray([R[:,j]<=z for j,z in candidates],dtype=float)
  L=B@E;V=B@Q
 return L,V
