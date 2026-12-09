import time, numpy as np
from .joint import RegionalJoint
from .cached import final_design
from .accuracy import design,safe
from .regional import root_pen
from .adaptive_views import choose_mix
from .joint_smoother import response
from .sampled_joint import solve
from .bank179 import bank,final_geometry,eval_geometry
class Model:
 def __init__(self,s,keep=4,cap=512,eps=.2,mode='hatevo64',steps=3,joint_cap=None):
  self.m=RegionalJoint(random_state=s,discovery=mode,discover_steps=steps);self.m.cache_design=True
  self.keep=keep;self.cap=cap;self.eps=eps;self.joint_cap=cap if joint_cap is None else joint_cap
 def fit(self,X,y):
  t=time.process_time();m=self.m.fit(X,y);t0=time.process_time()
  a,b=m.audit['a'],m.audit['b'];A,B=m.cached_split;beta=m.snapshot['beta'];C=m.cached_coords
  r=(y[a]-m.audit['inner_train'])/m.scale;e=(y[b]-m.audit['inner_val'])/m.scale
  best,pool=bank(m,A,B,beta,r,e,(tuple(z[a] for z in C),tuple(z[b] for z in C)),self.keep,self.cap,self.eps)
  self.recipe=choose_mix(pool,e,m.random_state+15231,best)[0];del pool,A,B;t1=time.process_time()
  self.X=X;self.Y=(y-m.center)/m.scale;self.spec=[(i,rec) for i,(rec,u) in m.local.items()]
  from .reuse207 import enabled,cached_design
  self.A,p=(cached_design if enabled() else final_design)(m,X,self.spec,C);self.beta=np.r_[m.root,*[u for rec,u in m.local.values()]]
  self.r0=(y-p)/m.scale
  self.geo,self.transforms=final_geometry(m,self.A,self.beta,self.r0,C,self.recipe,self.cap)
  nroot=len(m.grammar.active);pen=np.r_[root_pen(nroot,m.audit['lam']),np.full(self.A.shape[1]-nroot,m.local_lam)]
  self.c=solve(m,self.A,self.Y,self.beta,self.geo,pen,[.5],self.joint_cap)[.5]
  if not safe(self.c,nroot,self.spec):self.c=self.beta
  del m.cached_coords,m.cached_split
  self.timing=dict(base=t0-t,bank=t1-t0,joint=time.process_time()-t1);return self
 def predict(self,V):
  B=design(self.m,V,self.spec);ops=eval_geometry(self.m,self.X,V,self.A,B,self.beta,self.geo,self.transforms)
  return self.m.center+self.m.scale*response(self.A,B,self.Y,self.c,ops)
