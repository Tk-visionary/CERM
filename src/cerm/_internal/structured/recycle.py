"""Reuse nested shape dictionaries across residual updates.
For a fixed shape dictionary Z, reuse C,D,h at first visit.
Append cross moments for new active columns only and update h by
subtracting prediction changes, keeping the conditional ridge exact.
"""
import numpy as np
from .regional import chol,inv,sym
from .growth import hats
from .fast_hat import coordinate_t,penalty
from .stochastic_space import directions
from .discovery import feature_views
from .nested import raw_mom,center_mom,restrict

class Space:
 def __init__(self,sc,U,recs,mu,sd,w,ks):
  self.recs=recs;self.mu=mu;self.sd=sd;self.w=w
  self.scale=max(float(np.std(U@w)),.1);self.t=coordinate_t(U,w,self.scale)
  self.K=max(ks);self.ks=ks
  # Dense finest basis only for accepted directions, never candidate-wide Gram.
  B=hats(self.t,self.K);self.mean=B.mean(0);self.B=B-self.mean
  self.C=sc.X.T@self.B;self.D=self.B.T@self.B;self.h=self.B.T@sc.r
  self.r=sc.r.copy();self.p=sc.X.shape[1]
  self.R={k:hats(np.linspace(0,1,self.K),k) for k in ks if k!=self.K}
 def propose(self,sc):
  # X order remains root then accepted local columns. When another region
  # changes the root solution, residual changes without local X change.
  if sc.X.shape[1]>self.p:
   self.C=np.row_stack([self.C,sc.X[:,self.p:].T@self.B]);self.p=sc.X.shape[1]
  self.h+=self.B.T@(sc.r-self.r);self.r=sc.r.copy()
  K=sym(self.D-self.C.T@inv(sc.L,self.C));out=[]
  for k in self.ks:
   if k==self.K:S=K;h=self.h;mean=self.mean
   else:
    R=self.R[k];S=R.T@K@R;h=R.T@self.h;mean=self.mean@R
   R=penalty(k);c=inv(chol(sym(S+sc.lam*R)),h);g=float(h@c)
   a=np.sqrt(max(float(c@R@c),1e-30));c=c/a
   bd=float(max(abs(c.min()-mean@c),abs(c.max()-mean@c)))
   out.append((g,('hatshape',self.recs,self.mu,self.sd,self.w,self.scale,k,mean,c,bd)))
  return out

def create(sc,root_recs,rng,n,mode):
 ks=[k for k in (9,17,33) if k<=max(9,len(sc.r)//6)]
 spaces=[]
 for U,recs,mu,sd,_ in feature_views(sc.b.coords,sc.r,root_recs,sc.b.recs,False):
  # Initial search has the original 4 evolution waves for recycle,
  # two waves for recyclecheap. Fixed initial space set then reused.
  ws=directions(U,sc.r,rng,n//2,'short' if mode=='hatrecyclecheap' else True)
  spaces.extend(Space(sc,U,recs,mu,sd,w,ks) for w in ws)
 return spaces
