"""Inexact Newton with adaptive forcing and curvature reuse.
Same convex logistic objective and final gradient tolerance as 186.
The old-point SPD factor is a preconditioner, not the true Hessian.
Every accepted step uses actual penalized objective (Armijo)."""
import numpy as np
from scipy.special import expit
from scipy.linalg.blas import dsyrk
from .regional import chol,inv
from .fast_logistic import hessian,pcg
from .logistic import loss

def fit(A,y,pen,b=None,maxiter=35,pre=None,mode='adaptive',stats=None,state=None,sample=0):
 A=np.ascontiguousarray(A);b=np.zeros(A.shape[1]) if b is None else np.array(b,copy=True)
 if not np.any(b):
  q=np.clip(y.mean(),1e-5,1-1e-5);b[0]=np.log(q/(1-q))
 f=A@b;v=loss(y,f)+.5*float((pen*b)@b)
 if stats is None:stats={}
 for k in ('direct','pcg','matvec','fallback','iterations','line_trials','reused'):stats.setdefault(k,0)
 L=pre;oldg=None;lastH=None
 if L is not None:stats['reused']+=1
 for it in range(maxiter):
  p=expit(f);w=np.maximum(p*expit(-f),1e-12);g=A.T@(y-p)-pen*b
  gm=float(np.max(abs(g)));gn=float(np.linalg.norm(g))
  if gm<1e-7:break
  stats['iterations']+=1
  if L is not None and A.shape[1]>=12:
   # Forcing terms tighten at small gradient. Relative residual is
   # directly checked by PCG. No fixed approximation at convergence.
   if mode=='strict':eta=1e-8;limit=16
   elif mode=='loose':eta=min(.15,max(1e-8,.08*np.sqrt(gm)));limit=12
   elif mode=='forcing':eta=min(.25,max(1e-8,.1*np.sqrt(gm)));limit=12
   elif mode=='fixed2':eta=.03 if gm>1e-5 else 1e-8;limit=12
   elif mode=='eisen':eta=min(.25,max(1e-8,.4*(gn/oldg)**1.5 if oldg is not None else .05,.025*np.sqrt(gm)));limit=12
   else:eta=min(.08,max(1e-8,.025*np.sqrt(gm)));limit=12
   z,nn,ok=pcg(A,w,pen,g,L,limit=limit,rtol=eta)
   stats['pcg']+=1;stats['matvec']+=nn
   if not ok and sample and len(y)>max(2*sample,4*A.shape[1]):
    # deterministic uniform row subset; sampling affects only
    # preconditioning, never objective or exact matrix-vector product.
    ids=np.random.default_rng(18801+it).choice(len(y),sample,replace=False)
    Hs=hessian(A[ids],w[ids]*(len(y)/sample),pen);L=chol(Hs)
    z,nn,ok=pcg(A,w,pen,g,L,limit=16,rtol=eta)
    stats['matvec']+=nn;stats['sample_refresh']=stats.get('sample_refresh',0)+1
    # This is approximate curvature, not exact H. Keep previous H
    # only for a valid preconditioner across the regularization path.
    lastH=Hs
   if not ok:
    lastH=hessian(A,w,pen);L=chol(lastH);z=inv(L,g);stats['fallback']+=1;stats['direct']+=1
  else:
   lastH=hessian(A,w,pen);L=chol(lastH);z=inv(L,g);stats['direct']+=1
  df=A@z;s=1.;gd=float(g@z)
  while s>1e-7:
   c=b+s*z;ff=f+s*df;v0=loss(y,ff)+.5*float((pen*c)@c);stats['line_trials']+=1
   if v0<=v-1e-4*s*gd+1e-12:break
   s*=.5
  if s<=1e-7:break
  b=c;f=ff;v=v0;oldg=gn
  if np.max(abs(s*z))<1e-8:break
 # Check final gradient; if inexact iterations have stalled, use
 # the original exact/direct solver rather than silently accept.
 if np.max(abs(A.T@(y-expit(A@b))-pen*b))>=1e-7:
  from .fast_logistic import fit as direct
  b=direct(A,y,pen,b,mode='syrk',stats=stats)
  stats['polish']=stats.get('polish',0)+1
 if state is not None:
  state['L']=L
  state['H']=lastH
  state['pen']=pen.copy()
 return b
