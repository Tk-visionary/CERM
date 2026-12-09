"""Research solver: full class logits, class-specific block Jacobi preconditioner.
Mixed precision HVP only while away from stationarity; exact line search and
double-precision original gradient certificate. Fallback is existing solver.
"""
import numpy as np
from scipy.linalg import cho_solve
from .multiclass_head import fit_newton_softmax as original
from .linear_algebra import chol
from .native_multiclass227 import hvp,hvpf,terms
def project(x):return x-x.mean(1,keepdims=True)
def solve(A,Y,pen,start=None,w=None,*,tol=.003,mode='block'):
 n,p=A.shape;k=Y.shape[1]
 if w is not None or p>400 or k>32:return original(A,Y,pen,start,w)
 A=np.ascontiguousarray(A);Y=np.ascontiguousarray(Y)
 Af=A.astype(np.float32)
 if start is None:
  beta=np.zeros((p,k));beta[0]=np.log(np.maximum(Y.mean(0),1e-8))
 else: beta=start.copy()
 beta=project(beta)
 def ev(b):
  v,r,P=terms(A@b,Y)
  return v+.5*np.sum(pen[:,None]*b*b),project(A.T@r+pen[:,None]*b),P
 value,g,P=ev(beta)
 work=dict(hvp=0,steps=0,factors=0)
 for it in range(35):
  gm=np.max(abs(g))
  if gm<tol:break
  if not np.isfinite(gm):break
  try:
   if mode=='block':
    # Preconditioner acts on the contrast space via orthogonal projection.
    # Inverses are only approximate preconditioners; final solve is certified.
    W=np.maximum(P*(1-P),1e-10).astype(np.float32)
    invs=np.stack([cho_solve((chol((Af.T@(W[:,c,None]*Af)).astype(np.float64)+np.diag(pen)),True),np.eye(p),check_finite=False) for c in range(k)])
    work['factors']+=k
    def pre(z):return project(np.einsum('kij,kj->ik',invs,z.T,optimize=False))
   else:
    h=np.maximum(np.mean(P*(1-P),axis=1),1e-10).astype(np.float32)
    L=chol((Af.T@(h[:,None]*Af)).astype(np.float64)+np.diag(pen))
    Hinv=cho_solve((L,True),np.eye(p),check_finite=False)
    work['factors']+=1
    def pre(z):return project(Hinv@z)
  except np.linalg.LinAlgError:break
  use_float=gm>.003;Pf=np.ascontiguousarray(P,dtype=np.float32)
  def action(z):
   work['hvp']+=1
   if use_float:
    q=hvpf(Af@z.astype(np.float32),Pf)
    v=(Af.T@q).astype(np.float64)
   else:v=A.T@hvp(A@z,P)
   return project(v+pen[:,None]*z)
  r=-g.copy();d=np.zeros_like(r);s=pre(r);direction=s.copy();rr=np.sum(r*s)
  target=min(.45,max(.025,np.sqrt(np.linalg.norm(g)/max(1,np.sqrt(g.size)))*.2))*np.linalg.norm(g)
  for _ in range(70):
   if rr<=0 or not np.isfinite(rr):break
   q=action(direction);den=np.sum(q*direction)
   if den<=0 or not np.isfinite(den):break
   t=rr/den;d+=t*direction;r-=t*q
   if np.linalg.norm(r)<=target:break
   s=pre(r);rr1=np.sum(r*s)
   direction=s+(rr1/rr)*direction;rr=rr1
  descent=np.sum(g*d)
  if not np.isfinite(descent) or descent>=0:break
  alpha=1.
  for _ in range(24):
   b=project(beta+alpha*d);v,gg,pr=ev(b)
   if np.isfinite(v) and v<=value+1e-4*alpha*descent:break
   alpha*=.5
  else:break
  beta,value,g,P=b,v,gg,pr;work['steps']+=1
 # independent gradient in original full space
 from scipy.special import softmax
 pr=softmax(A@beta,axis=1);gm=float(np.max(abs(A.T@(pr-Y)+pen[:,None]*beta)))
 if not np.isfinite(gm) or gm>max(1e-4,tol*1.1):
  b,diag=original(A,Y,pen,beta,w);diag.update(fallback227=True,work227=work)
  return b,diag
 return beta,dict(solver='native_fast227',converged=True,gradient_inf=gm,objective=float(value),**work)
