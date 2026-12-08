"""Local likelihood correction of a global CERM logit.
Frozen training donor logits; optional one-step leave-one-out adjustment.
True validation log loss selects a bounded offset and optional temperature.
No outer labels. All neighbors used only from training donors."""
import numpy as np, time
from scipy.special import expit
from scipy.spatial import cKDTree
from scipy.linalg import solve_triangular
from .regional import chol
from .fast_logistic import hessian
from .logistic import loss
from .model187 import AdaptiveBinary

def loo(A,y,b,pen):
 f=A@b;p=expit(f);w=p*expit(-f)
 L=chol(hessian(A,np.maximum(w,1e-12),pen))
 v=solve_triangular(L,A.T,lower=True,check_finite=False)
 h=np.sum(v*v,axis=0)
 return f-np.clip(h*(y-p)/np.maximum(1-w*h,.1),-4.,4.)

def make_metrics(C,A,b,r,wide=True):
 raw=np.clip(C[2],-1.5,1.5);rank=C[1]
 f=A@b
 # Learned geometry based on standardized contribution magnitude.
 mu=A.mean(0);sd=A.std(0);s=abs(b)*sd
 ix=np.argsort(-s,kind='stable')[:8];ix=ix[sd[ix]>1e-8]
 def descriptor(mode,idx=None):
  return (mode,idx)
 specs=[('raw',None),('rank',None),('logit',None)]
 if len(ix):specs.append(('learned',tuple(ix.tolist())))
 # Cheap residual- and signal-based axis shortlist, no validation labels.
 if wide:
  d=raw.shape[1];score=[]
  for j in range(d):
   z=np.minimum((np.clip(C[0][:,j],0,1)*8).astype(int),7)
   h=np.bincount(z,weights=r,minlength=8);n=np.bincount(z,minlength=8)
   score.append(np.sum(h*h/(n+3)))
  ix1=np.argsort(-np.array(score),kind='stable')[:min(4,d)]
  for j in ix1[:2]:specs.append(('rank',(int(j),)))
  if len(ix1)>1:specs.append(('rank',tuple(ix1[:2].tolist())))
  # Discriminative weighted distances by marginal coefficient influence.
  # Scale all original coordinates, retain every dimension.
  q=raw-raw.mean(0);c=(q.T@(f-f.mean()))**2/np.maximum(np.sum(q*q,axis=0),1e-8)
  ww=np.sqrt(np.clip(.25+.75*c/max(c.mean(),1e-12),.25,4.))
  specs.append(('weighted',tuple(ww.tolist())))
 return specs

def metric(C,A,b,key,state=None):
 mode,idx=key
 raw=np.clip(C[2],-1.5,1.5)
 if mode=='raw':return raw,state
 if mode=='rank':return C[1] if idx is None else C[1][:,idx],state
 if mode=='weighted':return raw*np.array(idx),state
 if mode=='logit':
  z=A@b
  if state is None:state=max(float(z.std()),.5)
  return np.c_[raw/np.sqrt(raw.shape[1]),np.clip(z/state,-5,5)],state
 if mode=='learned':
  Z=A[:,idx]
  if state is None:
   mu=Z.mean(0);sd=np.maximum(Z.std(0),1e-8);w=np.sqrt(abs(b[list(idx)])*sd);w/=max(float(np.linalg.norm(w)),1e-12);state=(mu,sd,w)
  mu,sd,w=state
  return np.c_[raw/np.sqrt(raw.shape[1]),np.clip((Z-mu)/sd,-4,4)*w],state
 raise ValueError(key)

def offsets(ds,ix,y,f,ks=(16,64),ridge=.1,exact=True):
 out={}
 for k in sorted(set(min(k,len(y)) for k in ks)):
  I=ix[:,:k];D=ds[:,:k];h=np.maximum(D[:,-1:],1e-8)
  w=np.exp(-2*(D/h)**2);yy=y[I];ff=f[I];p=expit(ff)
  # Penalized local intercept, regularization measured in effective
  # neighbor counts. For exact mode damp Newton, line search by row.
  z=np.clip(np.sum(w*(yy-p),axis=1)/(np.sum(w*p*(1-p),axis=1)+ridge),-2.5,2.5)
  if exact:
   for _ in range(5):
    p=expit(ff+z[:,None]);g=np.sum(w*(yy-p),axis=1)-ridge*z
    H=np.sum(w*p*(1-p),axis=1)+ridge
    step=np.clip(g/H,-1,1);z=np.clip(z+step,-3,3)
  out[k]=z
 return out

def rank_offset(y,f,z,guard=.0,cal=False):
 old=np.logaddexp(0,f)-y*f;best=(0.,0.,1.,0.)
 # Finite grid; avoid optimizing hundreds of parameters on small validation.
 for a in (.25,.5,1.):
  q=f+a*z;new=np.logaddexp(0,q)-y*q;g=old-new
  score=float(g.mean()-guard*g.std()/np.sqrt(len(y))-.0005*old.mean())
  if score>best[0]:best=(score,a,1.,0.)
 return best

def calibrate(y,f,guard):
 old=np.logaddexp(0,f)-y*f;best=(0.,1.,0.)
 for s in (.65,.8,1.,1.25,1.5,2.):
  for b in (-.3,0.,.3):
   q=s*f+b;new=np.logaddexp(0,q)-y*q;g=old-new
   score=float(g.mean()-guard*g.std()/np.sqrt(len(y))-.001*old.mean())
   if score>best[0]:best=(score,s,b)
 return best

class Local(AdaptiveBinary):
 def __init__(self,s,steps=0,donor='loo',wide=True,guard=.5,cal=False,ks=(16,64),quick=False,path_screen=None,gate=False):
  super().__init__(s,'adaptive',gram=True,batch=True);self.steps=steps
  self.donor=donor;self.wide=wide;self.guard=guard;self.cal=cal;self.ks=ks;self.quick=quick;self.path_screen=path_screen;self.gate=gate
 def select_correction(self,X,y,a,b,A,B,c,pen,coords):
  start=time.process_time();C=tuple(z[a] for z in coords);V=tuple(z[b] for z in coords)
  ya,yb=y[a],y[b];f=A@c;v=B@c
  ff=loo(A,ya,c,pen) if self.donor=='loo' else f
  self.recipe=None;self.calibration=(1.,0.)
  if self.cal:
   _,s,t=calibrate(yb,v,self.guard);self.calibration=(s,t);v=s*v+t;ff=s*ff+t
  r=ya-expit(ff);best=0.
  if self.gate and float(np.mean(np.logaddexp(0,v)-yb*v))>.15 and self.cal:
   # Disable extra calibration for difficult tasks; recompute offsets
   # with original logits. A validation-only heuristic.
   self.calibration=(1.,0.);v=B@c;ff=loo(A,ya,c,pen) if self.donor=='loo' else f
   r=ya-expit(ff)
  keys=make_metrics(C,A,c,r,self.wide)
  if self.quick:keys=[k for k in keys if k[0] in ('raw','rank','logit') and k[1] is None]
  for key in keys:
   U,st=metric(C,A,c,key);W,_=metric(V,B,c,key,st)
   kmax=min(max(self.ks),len(ya));ds,ix=cKDTree(U).query(W,k=kmax,workers=1)
   for k,z in offsets(ds,ix,ya,ff,self.ks,exact=not self.quick).items():
    g,a0,_,_=rank_offset(yb,v,z,self.guard)
    if g>best:best=g;self.recipe=(key,k,a0)
  self.correction_cpu=time.process_time()-start
 def finish_correction(self,X,y,A,C):
  t=time.process_time();self.local_state=None
  if self.recipe is not None:
   key,k,a=self.recipe;U,st=metric(C,A,self.beta,key)
   f=loo(A,y,self.beta,self.pen) if self.donor=='loo' else A@self.beta
   s,b=self.calibration;self.local_state=(cKDTree(U),st,np.asarray(y),s*f+b)
  self.correction_cpu+=time.process_time()-t
 def predict_proba(self,X):
  A=self.transform(X);s,b=self.calibration;f=s*(A@self.beta)+b
  if self.local_state is not None:
   key,k,a=self.recipe;tree,st,y,ff=self.local_state
   C=self.m.grammar.coords(X);W,_=metric(C,A,self.beta,key,st)
   ds,ix=tree.query(W,k=k,workers=1)
   f+=a*offsets(ds,ix,y,ff,(k,),exact=not self.quick)[k]
  p=np.clip(expit(f),1e-7,1-1e-7);return np.c_[1-p,p]
