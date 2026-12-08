"""Exact profiled quadratic gain with shared triangular whitened cross
moments, processed together for all directions of one view."""
from .losses import LOGISTIC
import numpy as np
from scipy.special import expit
from scipy.linalg import solve_triangular
from .faster_binary import *
def shapes(A,y,b,pen,C,ix,seed,budget,lam,cache,context=None):
 if context is None:
  f=A@b;r,w=LOGISTIC.newton_terms(y,f);w=np.maximum(w,1e-12)
  H=chol(sym(A.T@(w[:,None]*A))+np.diag(pen))
 else:H,w,r=context
 g=A.T@r-pen*b;u=inv(H,g);out=[]
 views=cache.select(r[ix]);rng=np.random.default_rng(seed)
 ks=[k for k in (9,17,33) if k<=max(9,len(ix)//6)];K=max(ks)
 sw=np.sqrt(w[ix]);AW=np.ascontiguousarray(A[ix]*sw[:,None]);rw=r[ix]/sw
 for U,recs,mu,sd,_ in views:
  items=[];crosses=[]
  for d in directions(U,r[ix],rng,budget//2,True):
   scale=max(float(np.std(U@d)),.1);t=coordinate_t(U,d,scale)
   raw=raw_mom(AW,rw,sw,t,K);mean=raw[3]/raw[-1][0]
   cross,D,h,_=center_mom(raw,mean)
   items.append((d,scale,D,h-cross.T@u,mean));crosses.append(cross)
  if not crosses:continue
  V=solve_triangular(H,np.column_stack(crosses),lower=True,check_finite=False)
  for j,(d,scale,D,h,mean) in enumerate(items):
   v=V[:,j*K:(j+1)*K];S=sym(D-v.T@v)
   for k in ks:
    if k==K:M=S;q=h;z=mean
    else:
     R=restriction(K,k);M=sym(R.T@S@R);q=R.T@h;z=mean@R
    R=penalty(k);c=inv(chol(sym(M+lam*R)),q);gain=.5*float(q@c)
    a=np.sqrt(max(float(c@R@c),1e-30));c/=a
    bd=float(max(abs(c.min()-z@c),abs(c.max()-z@c)))
    out.append((gain,('hatshape',recs,mu,sd,d,scale,k,z,c,bd)))
 return sorted(out,key=lambda x:x[0],reverse=True),(H,w,r)
