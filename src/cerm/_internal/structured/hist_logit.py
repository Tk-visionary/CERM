"""Offset-logistic histogram functions. No neighbor queries or dense
feature-candidate Gram. Smooth regularized Newton steps using residual
and curvature bin sums; accept on actual inner validation log loss."""
import time, numpy as np
from functools import lru_cache
from scipy.special import expit
from scipy.linalg import solve
from .model187 import AdaptiveBinary
from .losses import LOGISTIC
from .local_logit import calibrate

def coord(C,f,mode,scale):
 if mode=='rank':return np.clip(C[0],0,1)
 if mode=='raw':return np.clip((C[2]+1.5)/3,0,1)
 if mode=='logit':return (.5+.5*np.tanh(f/scale))[:,None]
 raise ValueError(mode)

def bins(U,ax,k):
 Z=np.minimum((np.clip(U[:,ax],0,1)*k).astype(np.int32),k-1)
 return Z[:,0] if len(ax)==1 else k*Z[:,0]+Z[:,1]

@lru_cache(None)
def roughness(k,d,lam):
 E=np.diff(np.eye(k),axis=0);Q=E.T@E
 R=Q if d==1 else np.kron(Q,np.eye(k))+np.kron(np.eye(k),Q)
 return lam*(np.eye(k**d)+.75*R)

def moment(ids,r,w,size):
 return np.bincount(ids,weights=r,minlength=size),np.bincount(ids,weights=w,minlength=size)

def offset(ids,f,y,k,d,lam,iterations=1,terms=None):
 R=roughness(k,d,lam);q=np.zeros(k**d)
 for it in range(iterations):
  r,w=terms if it==0 and terms is not None else LOGISTIC.histogram_terms(y,f+q[ids])
  h,v=moment(ids,r,w,len(q))
  H=R+np.diag(v);g=h-R@q
  step=solve(H,g,assume_a='pos',check_finite=False)
  q=np.clip(q+np.clip(step,-2.,2.),-3.,3.)
 return q

def candidates(C,f,y,wide=True,keep=12,terms=None,coordinates=None):
 r,w=LOGISTIC.histogram_terms(y,f) if terms is None else terms;out=[]
 scale=max(float(np.std(f)),.5)
 from .fused_native import hist_moments
 def scores(U,k,axes):
  fused=hist_moments(U,r,w,k,axes)
  if fused is not None:
   g,v=fused
   return np.sum(g*g/(v+1.),axis=1).tolist()
  out=[]
  for ax in axes:
   ids=bins(U,ax,k);g,v=moment(ids,r,w,k**len(ax))
   out.append(float(np.sum(g*g/(v+1.))))
  return out
 for mode in ('rank','raw','logit'):
  U=coord(C,f,mode,scale) if coordinates is None else coordinates[mode]
  d=U.shape[1]
  axes=[(j,) for j in range(d)]
  val=scores(U,8,axes)
  out.extend((z,mode,ax,8,scale) for z,ax in zip(val,axes))
  top=[j for _,j in sorted(zip(val,range(d)),reverse=True)[:min(d,8)]]
  axes=[(j,) for j in top[:4]]
  out.extend((z,mode,ax,16,scale) for z,ax in zip(scores(U,16,axes),axes))
  if wide:
   axes=[(i,j) for ii,i in enumerate(top) for j in top[ii+1:]]
   out.extend((z,mode,ax,6,scale) for z,ax in zip(scores(U,6,axes),axes))
 # Retain both marginal and interaction candidates.
 one=sorted([v for v in out if len(v[2])==1],reverse=True)[:keep//2]
 two=sorted([v for v in out if len(v[2])==2],reverse=True)[:keep//2]
 return one+two

class Hist(AdaptiveBinary):
 def __init__(self,s,rounds=2,guard=.5,lam=1.,wide=True,cal=False,head='safe',iterations=1):
  super().__init__(s,'adaptive',gram=True,batch=True)
  self.steps=0;self.path_screen=head;self.rounds=rounds;self.guard=guard;self.hl=lam;self.wide=wide;self.cal=cal;self.iterations=iterations
 def select_correction(self,X,y,a,b,A,B,c,pen,coords):
  t=time.process_time();C=tuple(z[a] for z in coords);V=tuple(z[b] for z in coords)
  f=A@c;v=B@c;ya,yb=y[a],y[b];self.hrecs=[];self.recipe=None
  self.calibration=(1.,0.)
  if self.cal:
   _,s,z=calibrate(yb,v,self.guard)
   if np.mean(LOGISTIC.pointwise(yb,v))<.15:self.calibration=(s,z);f=s*f+z;v=s*v+z
  for _ in range(self.rounds):
   old=LOGISTIC.pointwise(yb,v);best=None;score=0.
   # Cache terms and transformed coordinates for the whole correction
   # round. Candidate offsets all start at zero, hence share these terms.
   terms=LOGISTIC.histogram_terms(ya,f)
   scale=max(float(np.std(f)),.5)
   coords={mode:coord(C,f,mode,scale) for mode in ('rank','raw','logit')}
   valid={mode:coord(V,v,mode,scale) for mode in coords}
   for _,mode,ax,k,scale in candidates(C,f,ya,self.wide,terms=terms,coordinates=coords):
    ia=bins(coords[mode],ax,k);ib=bins(valid[mode],ax,k)
    q=offset(ia,f,ya,k,len(ax),self.hl,self.iterations,terms=terms)
    for amp in (.5,1.):
     vv=v+amp*q[ib];g=old-(LOGISTIC.pointwise(yb,vv))
     z=float(g.mean()-self.guard*g.std()/np.sqrt(len(v))-.001*old.mean())
     if z>score:score=z;best=(mode,ax,k,scale,amp,q,ia,ib)
   if best is None:break
   mode,ax,k,scale,amp,q,ia,ib=best
   f+=amp*q[ia];v+=amp*q[ib];self.hrecs.append((mode,ax,k,scale,amp))
  self.recipe=self.hrecs;self.correction_cpu=time.process_time()-t
 def finish_correction(self,X,y,A,C):
  t=time.process_time();s,b=self.calibration;f=s*(A@self.beta)+b;self.hcoef=[]
  for mode,ax,k,scale,amp in self.hrecs:
   ix=bins(coord(C,f,mode,scale),ax,k);q=offset(ix,f,y,k,len(ax),self.hl,self.iterations)
   f+=amp*q[ix];self.hcoef.append(q)
  self.correction_cpu+=time.process_time()-t
 def predict_proba(self,X):
  s,b=self.calibration;f=s*(self.transform(X)@self.beta)+b
  if self.hrecs:
   C=self.m.grammar.coords(X)
   for (mode,ax,k,scale,amp),q in zip(self.hrecs,self.hcoef):
    f+=amp*q[bins(coord(C,f,mode,scale),ax,k)]
  p=np.clip(LOGISTIC.response(f),1e-7,1-1e-7);return np.c_[1-p,p]
