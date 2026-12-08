"""Exact weighted Hessian product via symmetric BLAS, and inexact
Newton/PCG with an old-point Cholesky preconditioner. Converges the
same penalized logistic objective; direct fallback if Krylov stalls."""
import numpy as np
from scipy.special import expit
from scipy.linalg.blas import dsyrk
from .regional import chol,inv,sym
from .logistic import loss

def hessian(A,w,pen):
 # SYRK uses only lower triangle; mirror for scipy Cholesky.
 T=np.asfortranarray(A*np.sqrt(w)[:,None])
 H=dsyrk(1.,T,trans=1,lower=1)
 H=H+np.tril(H,-1).T
 H.flat[::len(pen)+1]+=pen
 return H

def pcg(A,w,pen,g,L,limit=16,rtol=1e-8):
 x=np.zeros_like(g);r=g.copy()
 z=inv(L,r);d=z.copy();rz=float(r@z)
 tol=max(1e-11,rtol*np.linalg.norm(g))
 if np.linalg.norm(r)<=tol:return x,0,True
 for j in range(limit):
  v=A.T@(w*(A@d))+pen*d
  den=float(d@v)
  if den<=0 or not np.isfinite(den):break
  a=rz/den;x+=a*d;r-=a*v
  if np.linalg.norm(r)<=tol:return x,j+1,True
  z=inv(L,r);rz1=float(r@z)
  if rz1<=0 or not np.isfinite(rz1):break
  d=z+(rz1/rz)*d;rz=rz1
 return x,limit,False

def fit(A,y,pen,b=None,maxiter=35,pre=None,mode='syrk',stats=None):
 A=np.ascontiguousarray(A);b=np.zeros(A.shape[1]) if b is None else np.array(b,copy=True)
 if not np.any(b):
  q=np.clip(y.mean(),1e-5,1-1e-5);b[0]=np.log(q/(1-q))
 f=A@b;v=loss(y,f)+.5*float((pen*b)@b)
 if stats is None:stats={}
 stats.setdefault('direct',0);stats.setdefault('pcg',0);stats.setdefault('matvec',0);stats.setdefault('fallback',0)
 L=pre
 for _ in range(maxiter):
  p=expit(f);w=np.maximum(p*expit(-f),1e-12);g=A.T@(y-p)-pen*b
  if np.max(abs(g))<1e-7:break
  if mode=='pcg' and L is not None and A.shape[1]>=24:
   z,nn,ok=pcg(A,w,pen,g,L,limit=16)
   stats['pcg']+=1;stats['matvec']+=nn
   if not ok:
    L=chol(hessian(A,w,pen));z=inv(L,g);stats['fallback']+=1;stats['direct']+=1
  else:
   L=chol(hessian(A,w,pen));z=inv(L,g);stats['direct']+=1
  df=A@z;s=1.;gd=float(g@z)
  while s>1e-7:
   c=b+s*z;ff=f+s*df;v0=loss(y,ff)+.5*float((pen*c)@c)
   if v0<=v-1e-4*s*gd+1e-12:break
   s*=.5
  if s<=1e-7:break
  b=c;f=ff;v=v0
  if np.max(abs(s*z))<1e-8:break
 return b

def extend(L,C,D):
 from scipy.linalg import solve_triangular
 t=solve_triangular(L,C,lower=True,check_finite=False)
 s=np.sqrt(max(float(D-t@t),1e-16))
 out=np.zeros((len(L)+1,len(L)+1));out[:-1,:-1]=L;out[-1,:-1]=t;out[-1,-1]=s
 return out
