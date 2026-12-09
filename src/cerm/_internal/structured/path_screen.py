"""Single anchor penalized logistic solve; screen adjacent ridge heads
using profiled Newton directions. Exact final selected inner head.
Selection approximates the original validation ridge path, not a
certificate that the same penalty is selected."""
from .losses import LOGISTIC
import numpy as np
from scipy.special import expit
from .regional import chol,inv
from .fast_logistic import hessian
from .adaptive_logistic import fit
from .logistic import loss,objective
def select(A,B,y,v,G,stats,mode,policy):
 p=A.shape[1];pen=np.full(p,.5);pen[0]=1e-6
 pi=np.clip(y.mean(),1e-5,1-1e-5)
 c=fit(A,y,pen,pre=chol(pi*(1-pi)*G+np.diag(pen)),mode=mode,stats=stats)
 f=A@c;r,w=LOGISTIC.newton_terms(y,f);w=np.maximum(w,1e-12)
 H=hessian(A,w,pen);g=A.T@r-pen*c
 import os
 from .reuse207 import enabled
 reuse=os.environ.get("CERM_FINAL_REUSE_207","scale" if enabled() else "off")!="off"
 out=[(loss(v,B@c),.5,c,pen,chol(H) if reuse else None)]
 if policy=='anchor':return out[0]
 for lam in (.1,2.):
  pp=np.full(p,lam);pp[0]=1e-6
  M=H.copy();M.flat[::p+1]+=pp-pen;L=chol(M)
  grad=g+(pen-pp)*c;d=inv(L,grad);s=1.
  old=objective(A,y,c,pp)
  while s>1e-7 and objective(A,y,c+s*d,pp)>old:s*=.5
  z=c+s*d
  out.append((loss(v,B@z),lam,z,pp,L))
 best=min(out,key=lambda q:q[0])
 if best[1]==.5:return best
 _,lam,z,pp,L=best
 if policy=='safe':
  # Screening first; compare exact best non-anchor with exact anchor.
  # Still not exact full-grid validation selection.
  z=fit(A,y,pp,z,pre=L,mode=mode,stats=stats)
  q=(loss(v,B@z),lam,z,pp,L)
  return min(out[0],q,key=lambda x:x[0])
 return best
