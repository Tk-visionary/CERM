"""Freeze residual geometry; jointly fit basis and leave-one-out smoother.
Actual prediction retains original clipping. The quadratic training
criterion is the UNCLIPPED leave-one-out response. No test labels.
"""
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from .optimizers import solve_mixed_moments
from .regional import chol,inv,root_pen
from .accuracy import design,safe
from .adaptive_views import metric

def operator(U,V,k,kind,loo=False):
 n,d=U.shape;k=min(k,n-1 if loo else n)
 if k<3:return csr_matrix((len(V),n))
 ds,ix=cKDTree(U).query(V,k=k+int(loo),workers=1)
 if loo:
  assert len(U)==len(V)
  # Remove actual self index, not merely the first zero-distance row.
  mask=ix!=np.arange(n)[:,None]
  order=np.argsort(~mask,axis=1,kind='stable')[:,:k]
  ds=np.take_along_axis(ds,order,axis=1);ix=np.take_along_axis(ix,order,axis=1)
  assert np.all(ix!=np.arange(n)[:,None])
 vals=np.empty_like(ds)
 for lo in range(0,len(V),128):
  hi=min(lo+128,len(V));I=ix[lo:hi];D=ds[lo:hi]
  h=np.maximum(D[:,-1],1e-8);w=np.exp(-2*(D/h[:,None])**2);w/=w.sum(1,keepdims=True)
  if kind=='mean':vals[lo:hi]=w;continue
  Z=(U[I]-V[lo:hi,None,:])/h[:,None,None];ridge=.05
  if kind=='quadratic':
   i,j=np.triu_indices(d);Z=np.concatenate([Z,Z[:,:,i]*Z[:,:,j]],axis=2);ridge=.12
  from .fast_neighbors import weights
  vals[lo:hi]=weights(Z,w,ridge)
 return csr_matrix((vals.ravel(),(np.repeat(np.arange(len(V)),k),ix.ravel())),shape=(len(V),n))

def geometry(m,X,A,beta,y,recipe,r=None):
 if r is None:r=y-A@beta
 return [(key,k,kind,w,metric(m,X,X[:1],A,A[:1],beta,r,key)[0]) for (key,k,kind),w in recipe if w>0]

def train_ops(geo):
 return [(w,operator(U,U,k,kind,loo=True)) for key,k,kind,w,U in geo]

def val_ops(m,X,V,A,B,beta,y,geo,r=None):
 if r is None:r=y-A@beta
 return [(w,operator(U,metric(m,X,V,A,B,beta,r,key)[1],k,kind)) for key,k,kind,w,U in geo]

def response(A,B,y,beta,ops,clip=True):
 r=y-A@beta;p=B@beta;cap=3*max(float(r.std()),1e-12)
 for w,S in ops:
  q=S@r;p=p+w*(np.clip(q,-cap,cap) if clip else q)
 return p

def sufficient(A,y,ops):
 D=A.copy();v=y.copy()
 for w,S in ops:D-=w*(S@A);v-=w*(S@y)
 return A.T@A,A.T@y,D.T@D,D.T@v

def solve(m,A,y,beta,geo,pen,etas):
 ops=train_ops(geo);H,h,G,g=sufficient(A,y,ops)
 out={0.:beta}
 for eta in etas:
  if eta==0:continue
  out[eta]=solve_mixed_moments(H,h,G,g,pen,eta)
 return out

def tupleize(a):return tuple(tupleize(x) for x in a) if isinstance(a,(list,tuple)) else a

def evaluate(m,X,y,V,recipe):
 recipe=tupleize(recipe)
 etas=(.25,.5,.9)
 a=m.audit['a'];b=m.audit['b'];Y=(y-m.center)/m.scale
 spec=m.snapshot['spec'];beta=m.snapshot['beta'];s=len(m.root)
 t=time.process_time();A=design(m,X[a],spec);B=design(m,X[b],spec)
 nroot=len(m.grammar.active)
 pen=np.r_[root_pen(nroot,m.audit['lam']),np.full(A.shape[1]-nroot,m.local_lam)]
 r0=(y[a]-m.audit["inner_train"])/m.scale
 geo=geometry(m,X[a],A,beta,Y[a],recipe,r0)
 vp=val_ops(m,X[a],X[b],A,B,beta,Y[a],geo,r0)
 coeff=solve(m,A,Y[a],beta,geo,pen,etas)
 base=response(A,B,Y[a],beta,vp);e=Y[b]-base
 eligible={0.:0.};scores={}
 for eta,c in coeff.items():
  if not safe(c,nroot,spec):continue
  pred=response(A,B,Y[a],c,vp);d=e*e-(Y[b]-pred)**2
  scores[eta]=float(d.mean()/max(np.mean(e*e),1e-20))
  if d.mean()>.5*d.std()/np.sqrt(len(d))+.001*np.mean(e*e):eligible[eta]=float(d.mean())
 chosen=max(eligible,key=eligible.get)
 cv_cpu=time.process_time()-t
 # Original full-training selected geometry, then either old coefficients
 # or newly solved coefficients. No final geometry iteration.
 t=time.process_time();spec=[(i,rec) for i,(rec,u) in m.local.items()]
 A=design(m,X,spec);beta=np.r_[m.root,*[u for rec,u in m.local.values()]]
 pen=np.r_[root_pen(nroot,m.audit['lam']),np.full(A.shape[1]-nroot,m.local_lam)]
 r0=(y-m.predict(X))/m.scale
 geo=geometry(m,X,A,beta,Y,recipe,r0)
 coeff=solve(m,A,Y,beta,geo,pen,sorted({.5,chosen}))
 final_cpu=time.process_time()-t
 B=design(m,V,spec);vp=val_ops(m,X,V,A,B,beta,Y,geo,r0)
 out={}
 for k,eta in [('old',0.),('fixed',.5),('gate',chosen)]:
  c=coeff[eta]
  if not safe(c,nroot,spec):eta=0.;c=beta
  p=m.center+m.scale*response(A,B,Y,c,vp)
  out[k]=dict(p=p,eta=eta,extra_cpu=cv_cpu+final_cpu,scores={str(k):v for k,v in scores.items()},recipe=recipe)
 return out
