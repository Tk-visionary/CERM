"""Exact multiresolution hat moments, then trial only in coefficient space.
Coarse grids are restrictions of the finest grid. Original measure,
no sampling, no approximated losses. Native sparse row accumulation.
"""
import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
from .growth import hats
from .regional import chol,inv,sym
from .kernels import native_function
ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')

def raw_mom(A,y,phi,t,k):
 A=np.ascontiguousarray(A,dtype=float);n,s=A.shape
 args=[np.ascontiguousarray(x,dtype=float) for x in (y,phi,t)]
 C=np.zeros((k,s));d=np.zeros(k);off=np.zeros(k-1);h=np.zeros(k)
 m=np.zeros(k);z=np.zeros(k);cp=np.zeros(s);o=np.zeros(3)
 fn=native_function('hatmom.c','hatmom',[ptr]*4+[ct.c_int]*3+[ptr]*8)
 if fn is not None:
  fn(A,*args,n,s,k,C,d,off,h,m,z,cp,o)
 else:
  yy,ph,tt=args
  # Sparse two-entry row moments; the bounded hat width permits
  # a dense reference design without an n-by-n allocation.
  P=hats(tt,k)*ph[:,None]
  D0=P.T@P;C[:]=P.T@A;d[:]=np.diag(D0);off[:]=np.diag(D0,1)
  h[:]=P.T@yy;m[:]=P.T@ph;z[:]=P.sum(0);cp[:]=A.T@ph
  o[:]=[ph@ph,ph@yy,ph.sum()]
 D=np.diag(d)+np.diag(off,1)+np.diag(off,-1)
 return C.T,D,h,m,z,cp,o

def center_mom(m,mu):
 C,D,h,v,z,cp,o=m
 return (C-cp[:,None]*mu,
         sym(D-np.outer(v,mu)-np.outer(mu,v)+o[0]*np.outer(mu,mu)),
         h-o[1]*mu,z-o[2]*mu)

def restrict(m,R):
 C,D,h,z=m
 return C@R,sym(R.T@D@R),R.T@h,R.T@z

def all_mom(A,B,y,v,phi,phiv,t,tv,ks,center):
 K=max(ks)
 raw=raw_mom(A,y,phi,t,K);rv=raw_mom(B,v,phiv,tv,K)
 mu=raw[3]/max(raw[-1][0],1e-30) if center else np.zeros(K)
 tr=center_mom(raw,mu);va=center_mom(rv,mu)
 ans={}
 for k in ks:
  if k==K:ans[k]=(tr,va,mu)
  else:
   assert (K-1)%(k-1)==0
   R=hats(np.linspace(0.,1.,K),k)
   ans[k]=(restrict(tr,R),restrict(va,R),mu@R)
 return ans

def score(A,Hv,hv,tr,va,R):
 C,D,h,_=tr;V,G,f,_=va
 U=solve_triangular(A.L,C,lower=True,check_finite=False)
 S=chol(sym(D+R-U.T@U));P=solve_triangular(A.L.T,U,lower=False,check_finite=False)
 q=h-C.T@A.z;a=inv(S,q)
 z=np.r_[A.z-P@a,a]
 h0=f-V.T@A.z-P.T@(hv-Hv@A.z)
 K=sym(G-V.T@P-P.T@V+P.T@Hv@P)
 loss=float(A.loss-2*h0@a+a@K@a)
 return dict(z=z,loss=loss,gain=float(q@a))
