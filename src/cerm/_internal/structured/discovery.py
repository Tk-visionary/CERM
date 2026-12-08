"""Conditional variable projection in the actual Stage137 joint objective.
Smooth ridge dictionaries in raw/rank/learned coordinates.
A fitted block is compiled into one atom with EXACT equivalent ridge
penalty and training gain. Validation never enters direction fitting.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from .regional import chol,inv,sym,matrix,bounds
from .growth import Recipes
def coordinate(C,rec):
 if rec[0]=='root_atom':return Recipes.eval(None,C,rec[1])
 from .regional import eval_rec
 return eval_rec(C,rec)
def coords_matrix(C,recs):
 return np.column_stack([coordinate(C,q) for q in recs])
def smooth(t,k):
 centers=np.linspace(-2.5,2.5,k);h=(centers[1]-centers[0])*.85
 # Omit common -t^2 term for stable softmax.
 a=t[:,None]*centers/(h*h)-centers*centers/(2*h*h)
 a-=a.max(1,keepdims=True);B=np.exp(a);B/=B.sum(1,keepdims=True)
 deriv=B*(centers-B@centers[:,None])/(h*h)
 return B,deriv

def eval_atom(C,rec):
 _,recs,mu,sd,w,k,c,bd=rec
 U=np.clip((coords_matrix(C,recs)-mu)/sd,-3.,3.)
 return smooth(U@w,k)[0]@c

class Problem:
 def __init__(self,X,r,P,U,k,lam):
  self.X=X;self.r=r;self.U=U;self.k=k;self.lam=lam
  self.L=chol(X.T@X+P)
  D=np.diff(np.eye(k),n=2,axis=0)
  self.R=lam*(np.eye(k)+2.*D.T@D)
  self.calls=0
 def evaluate(self,w,gradient=True):
  self.calls+=1
  scale=max(float(np.linalg.norm(w)),1e-12);u=w/scale
  B,dB=smooth(self.U@u,self.k);C=self.X.T@B
  Q=inv(self.L,C)
  M=B-self.X@Q
  S=chol(sym(B.T@M+self.R));h=B.T@self.r
  c=inv(S,h);gain=float(h@c)
  if not gradient:return gain,c,u
  # Envelope derivative. M is constant with respect to coordinate.
  res=self.r-M@c
  grad=2*self.U.T@(res*(dB@c))
  grad=(grad-u*(u@grad))/scale
  return gain,grad
 def compile(self,w):
  g,c,u=self.evaluate(w,False)
  scale=np.sqrt(max(float(c@self.R@c/self.lam),1e-30))
  c=c/scale
  return g,u,c,float(np.max(abs(c)))
 def optimize(self,w,maxiter):
  def f(u):
   a,b=self.evaluate(u);return -a,-b
  out=minimize(f,w,jac=True,method='L-BFGS-B',options=dict(maxiter=maxiter,maxls=12,ftol=1e-9,gtol=1e-6))
  return out.x

def local_problem(J,b,i):
 X=np.column_stack([b.F,b.A]);r=b.y-b.F@J.z-b.A@J.u[i]
 s=b.F.shape[1];p=b.A.shape[1]
 P=np.zeros((s+p,s+p))
 P[:s,:s]=sym(J.M-b.F.T@b.F+b.tr[0]@b.P)
 P[s:,s:]=b.lam*np.eye(p)
 return X,r,P

def feature_views(C,r,root_recs,local_recs,compose):
 d=C[0].shape[1];out=[]
 for mode in ('rank','raw'):
  recs=[(mode,j) for j in range(d)]
  if compose:
   # Reuse learned root shapes and existing local nonlinear functions.
   # Root recipes are evaluated in local clipped coordinates.
   recs.extend(('root_atom',q) for q in root_recs if q[0] in ('tensor','proj','quad','hinge'))
   recs.extend(q for q in local_recs if q[0] in ('shape','tensor','vshape','vproduct','vspan','perturb'))
  Z=coords_matrix(C,recs);mu=Z.mean(0);sd=Z.std(0)
  use=np.flatnonzero(sd>1e-7)
  if not len(use):continue
  U=np.clip((Z[:,use]-mu[use])/sd[use],-3.,3.)
  # Score nonlinear one-dimensional residual means using training only.
  score=[]
  for j in range(U.shape[1]):
   x=U[:,j];q=np.unique(np.quantile(x,np.linspace(0,1,9)))
   k=np.searchsorted(q[1:-1],x);n=np.bincount(k,minlength=8);h=np.bincount(k,weights=r,minlength=8)
   score.append(float(np.sum(h*h/(n+5.))))
  tol=1e-10*max(1.,float(r@r))
  order=np.argsort(-np.round(np.array(score)/tol),kind='stable')
  keep=[]
  for j in order:
   z=U[:,j];n=np.linalg.norm(z)
   if any(abs(z@U[:,k])>.98*n*np.linalg.norm(U[:,k]) for k in keep):continue
   keep.append(j)
   if len(keep)>=min(8,len(use)):break
  ix=use[keep];U=U[:,keep]
  out.append((U,tuple(recs[j] for j in ix),mu[ix],sd[ix],mode))
 return out

def seeds(U,r):
 n,d=U.shape;out=list(np.eye(d))
 z=U.T@r
 if np.linalg.norm(z)>1e-10:out.append(z/np.linalg.norm(z))
 H=U.T@U/n;v,V=eigh(H);W=(V/np.sqrt(np.maximum(v,.05)))@V.T
 T=U@W;v,V=eigh((T.T@(T*r[:,None]))/n)
 for j in np.argsort(-abs(v))[:min(3,d)]:
  z=W@V[:,j];out.append(z/max(np.linalg.norm(z),1e-30))
 keep=[]
 for w in out:
  w=w.copy()
  if w[int(np.argmax(abs(w)))]<0:w=-w
  if any(abs(w@v)>.997 for v in keep):continue
  keep.append(w)
 return keep

def proposals(J,b,i,root_recs,mode,maxiter=15):
 X,r,P=local_problem(J,b,i);n=len(r)
 out=[];calls=0;optimized=0;gain_ratios=[]
 for U,recs,mu,sd,view in feature_views(b.coords,r,root_recs,b.recs,mode=='compose'):
  for k in (7,13):
   if k>n//6:continue
   pr=Problem(X,r,P,U,k,b.lam)
   ws=seeds(U,r)
   initial=[(pr.evaluate(w,False)[0],w) for w in ws]
   initial.sort(key=lambda x:x[0],reverse=True)
   # Same best two starts in fixed and optimized arms.
   for g,w in initial[:2]:
    paths=[w]
    if mode!='fixed' and U.shape[1]>1:
     ww=pr.optimize(w,maxiter);paths.append(ww);optimized+=1
     gain_ratios.append(pr.evaluate(ww,False)[0]/max(g,1e-30))
    for ww in paths:
     gain,u,c,bd=pr.compile(ww)
     if gain<=1e-9 or not np.isfinite(c).all():continue
     rec=('vshape',recs,mu,sd,u,k,c,bd)
     # exact full training gain in the same ridge objective
     out.append((gain,rec))
   calls+=pr.calls
 return out,dict(calls=calls,optimized=optimized,gain_ratios=gain_ratios)

def grow(J,blocks,ids,root_recs,mode,steps,initial,cap):
 hist=[];stats=[];max_error=0.
 for step in range(steps):
  changed=False
  for i,b in enumerate(blocks):
   if len(b.recs)>=cap:continue
   pool,d=proposals(J,b,i,root_recs,mode)
   best=None;attempts=0
   for gain,rec in pool:
    z=eval_atom(b.coords,rec)[:,None];v=eval_atom(b.vcoords,rec)[:,None]
    tr=b.trial(z,v,[rec],());q=J.trial(i,tr);attempts+=1
    err=abs(q['gain']-gain)/max(1.,abs(gain));max_error=max(err,max_error)
    if err>1e-7:raise ArithmeticError(('compressed_gain',err))
    if not all(abs(u)@bounds(bb.recs+[rec] if j==i else bb.recs)<=6. for j,(bb,u) in enumerate(zip(blocks,q['u']))):continue
    if q['loss']>=J.loss-.0003*max(initial,1e-9):continue
    if best is None or q['loss']<best['loss']:best=q
   stats.append(dict(region=int(ids[i]),step=step,attempts=attempts,**d))
   if best is not None:
    J.accept(best);changed=True
    rec=best['t']['recs'][0]
    hist.append(dict(region=int(ids[i]),knots=rec[5],learned_coordinates=sum(q[0] not in ('raw','rank') for q in rec[1]),gain=best['gain'],loss=best['loss']))
  if not changed:break
 return dict(history=hist,stats=stats,max_gain_error=max_error)
