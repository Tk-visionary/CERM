"""Experimental adaptive binary CERM, logistic objective.
Stage137 supervised squared-loss representation used as a warm start;
new functions fit the profiled local Newton objective and are accepted
by true log loss after penalized logistic refitting. No test labels.
"""
import numpy as np
from scipy.special import expit
from .regional import chol,inv,sym,localcoords,subset
from .growth import hats
from .nested import raw_mom,center_mom
from .fast_hat import penalty,restriction,coordinate_t,value
from .cached_views import Views
from .stochastic_space import directions
from .joint import RegionalJoint
from .accuracy import design

from .losses import LOGISTIC
from .optimizers import penalized_value

def loss(y,f):
 return LOGISTIC.value(y,f)
def objective(A,y,b,p):
 return penalized_value(LOGISTIC,y,A@b,b,p)

def fit_logit(A,y,pen,b=None,maxiter=35):
 b=np.zeros(A.shape[1]) if b is None else np.array(b,copy=True)
 if not np.any(b):
  b[0]=LOGISTIC.initial_intercept(y)
 f=A@b;v=objective(A,y,b,pen)
 for _ in range(maxiter):
  r,w=LOGISTIC.newton_terms(y,f);w=np.maximum(w,1e-12)
  g=A.T@r-pen*b
  if np.max(abs(g))<1e-7:break
  H=sym(A.T@(w[:,None]*A))+np.diag(pen)
  z=inv(chol(H),g);s=1.
  while s>1e-7:
   c=b+s*z;v0=objective(A,y,c,pen)
   if v0<=v-1e-4*s*float(g@z)+1e-12:break
   s*=.5
  if s<=1e-7:break
  b=c;f=A@b;v=v0
  if np.max(abs(s*z))<1e-8:break
 return b

def weighted_mom(A,r,w,t,K):
 sw=np.sqrt(np.maximum(w,1e-12))
 raw=raw_mom(A*sw[:,None],r/sw,sw,t,K);mu=raw[3]/raw[-1][0]
 C,D,h,_=center_mom(raw,mu)
 return C,D,h,mu

def shapes(A,y,b,pen,C,ix,seed,budget,lam):
 f=A@b;r,w=LOGISTIC.newton_terms(y,f);w=np.maximum(w,1e-12)
 H=chol(sym(A.T@(w[:,None]*A))+np.diag(pen))
 # Current active gradient is nonzero only by numerical optimizer tolerance.
 # Include it in the quadratic profiled gradient to make score exact for
 # arbitrary current b as well.
 g=A.T@r-pen*b;u=inv(H,g)
 out=[]
 views=Views(subset(C,ix)).select(r[ix]);rng=np.random.default_rng(seed)
 ks=[k for k in (9,17,33) if k<=max(9,len(ix)//6)]
 for U,recs,mu,sd,_ in views:
  for d in directions(U,r[ix],rng,budget//2,True):
   scale=max(float(np.std(U@d)),.1);t=coordinate_t(U,d,scale);K=max(ks)
   cross,D,h,mean=weighted_mom(A[ix],r[ix],w[ix],t,K)
   S=sym(D-cross.T@inv(H,cross));h=h-cross.T@u
   for k in ks:
    if k==K:M=S;q=h;z=mean
    else:
     R=restriction(K,k);M=sym(R.T@S@R);q=R.T@h;z=mean@R
    R=penalty(k);c=inv(chol(sym(M+lam*R)),q);gain=.5*float(q@c)
    a=np.sqrt(max(float(c@R@c),1e-30));c/=a
    bd=float(max(abs(c.min()-z@c),abs(c.max()-z@c)))
    out.append((gain,('hatshape',recs,mu,sd,d,scale,k,z,c,bd)))
 return sorted(out,key=lambda x:x[0],reverse=True)

class Binary:
 def __init__(self,seed=0,steps=2,budget=32):
  self.seed=seed;self.steps=steps;self.budget=budget
 def fit(self,X,y):
  y=np.asarray(y,float);assert set(np.unique(y))=={0.,1.}
  m=RegionalJoint(random_state=self.seed,discovery='none');m.cache_design=True;m.fit(X,y)
  self.m=m;a,b=m.audit['a'],m.audit['b'];A,B=m.cached_split
  C=localcoords(m.cached_coords);Ca=subset(C,a);Cb=subset(C,b)
  ra=m.tree.route(m.cached_coords[0][a]);rb=m.tree.route(m.cached_coords[0][b])
  self.spec=list(m.snapshot['spec']);self.nbase=A.shape[1];self.extra=[];self.history=[]
  # Same regularization path for frozen control and perturb model.
  best=None
  for lam in (.1,.5,2.):
   pen=np.full(A.shape[1],lam);pen[0]=1e-6
   c=fit_logit(A,y[a],pen);v=loss(y[b],B@c)
   if best is None or v<best[0]:best=(v,lam,c,pen)
  before,lam,c,pen=best;self.lam=lam;initial=before
  # Grow only in regions with enough training and held-out points;
  # global shared support is fallback for small datasets.
  regions=[(i,ix,rb[i]) for i,ix in ra.items() if len(ix)>=32 and len(rb[i])>=8]
  if not regions:regions=[(-1,np.arange(len(a)),np.arange(len(b)))]
  for step in range(self.steps):
   changed=False
   for i,ia,ib in regions:
    pool=shapes(A,y[a],c,pen,Ca,ia,self.seed+18301+step*173+i*719,self.budget,lam)
    if not pool:continue
    f=A@c;r,w=LOGISTIC.newton_terms(y[a],f);w=np.maximum(w,1e-12)
    H=chol(sym(A.T@(w[:,None]*A))+np.diag(pen))
    best=None
    for g,rec in pool[:6]:
     if g<1e-7:continue
     z=np.zeros(len(a));v=np.zeros(len(b))
     z[ia]=value(subset(Ca,ia),rec);v[ib]=value(subset(Cb,ib),rec)
     Q=inv(H,A.T@(w*z));den=float((w*z)@z+lam-(w*z)@(A@Q));alpha=float(z@r)/max(den,1e-12)
     # Warm-start line search at a safe scale, then converge new head.
     z0=np.r_[c-Q*alpha,alpha];AA=np.column_stack([A,z]);BB=np.column_stack([B,v]);pp=np.r_[pen,lam]
     if objective(AA,y[a],z0,pp)>objective(A,y[a],c,pen):z0=np.r_[c,0.]
     cc=fit_logit(AA,y[a],pp,z0);vv=loss(y[b],BB@cc)
     if vv<before-.001*max(initial,1e-12) and (best is None or vv<best[0]):best=(vv,AA,BB,cc,pp,rec,g)
    if best is not None:
     v,A,B,c,pen,rec,g=best
     self.history.append(dict(step=step,region=int(i),width=rec[6],newton_gain=g,validation_gain=before-v))
     self.extra.append((int(i),rec));before=v;changed=True
   if not changed:break
  A=self.transform(X);self.pen=pen;self.beta=fit_logit(A,y,pen,c)
  del m.cached_coords,m.cached_split
  self.classes_=np.array([0,1]);return self
 def transform(self,X):
  m=self.m;A=design(m,X,self.spec);coords=m.grammar.coords(X);C=localcoords(coords);route=m.tree.route(coords[0]);out=[A]
  for i,rec in self.extra:
   ix=np.arange(len(X)) if i==-1 else route.get(i,np.empty(0,int))
   z=np.zeros(len(X))
   if len(ix):z[ix]=value(subset(C,ix),rec)
   out.append(z[:,None])
  return np.column_stack(out)
 def predict_proba(self,X):
  p=np.clip(LOGISTIC.response(self.transform(X)@self.beta),1e-7,1-1e-7)
  return np.column_stack([1-p,p])
 def predict(self,X):return (self.predict_proba(X)[:,1]>=.5).astype(int)

class OVR:
 def __init__(self,seed=0,steps=1,budget=32):
  self.seed=seed;self.steps=steps;self.budget=budget
 def fit(self,X,y):
  self.classes_=np.unique(y);self.models=[];self.history=[]
  for j,k in enumerate(self.classes_):
   m=Binary(self.seed+j*119,self.steps,self.budget).fit(X,(y==k).astype(int))
   self.models.append(m);self.history.extend(m.history)
  return self
 def predict_proba(self,X):
  p=np.column_stack([m.predict_proba(X)[:,1] for m in self.models]);return p/p.sum(1,keepdims=True)
 def predict(self,X):return self.classes_[self.predict_proba(X).argmax(1)]
