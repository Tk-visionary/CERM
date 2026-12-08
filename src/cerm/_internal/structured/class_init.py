"""Native binary initial dictionary. Training-only marginal screening,
conditional weighted gain for new root functions, true held-out log loss
for acceptance. Does not solve a surrogate regression problem.
"""
import time, numpy as np
from types import SimpleNamespace
from scipy.special import expit
from sklearn.model_selection import train_test_split
from .growth import Recipes
from .regional import chol,inv,localcoords,subset,matrix,FastPartition
from .signal_fast import SignalPartition
from .fast_initial_stats import pairs
from .fast_logistic import fit,hessian,extend
from .logistic import loss
from .growth import lattice

def compiler(X,y,s,axes=24,steps=3,split='signal'):
 t=time.process_time();a,b=train_test_split(np.arange(len(X)),test_size=.2,random_state=s+97)
 gram=Recipes(X[a]);C=gram.coords(X);Ca=subset(C,a);Cb=subset(C,b)
 ya=y[a];yb=y[b];n,d=X[a].shape;r=ya-ya.mean()
 # Score nonlinear marginal functions as well as signed correlations.
 # Sum bin residual energies, so axis selection is label-order invariant.
 scores=np.zeros(d)
 for U in (Ca[0],Ca[3]):
  for j in range(d):
   ix=np.minimum((U[:,j]*8).astype(int),7)
   h=np.bincount(ix,weights=r,minlength=8);c=np.bincount(ix,minlength=8)
   scores[j]=max(scores[j],float(np.sum(h*h/(c+3.))))
 keep=np.sort(np.argsort(-scores,kind='stable')[:min(axes,d)])
 base=[('one',)]+[(typ,int(j)) for typ in ('raw','rank') for j in keep]+[('hinge',int(j),.5) for j in keep]
 A=gram.matrix(Ca,base);B=gram.matrix(Cb,base);pen=np.full(len(base),.5);pen[0]=1e-6
 c=fit(A,ya,pen,mode='pcg');before=loss(yb,B@c);initial=before
 hist=[]
 # Fixed base candidate recipes. Quadratic candidates include every
 # retained pair; fitted two-dimensional tensor atoms only for top
 # four residual-binned interaction proposals. All use training labels.
 f=A@c;p=expit(f);r=ya-p;w=np.maximum(p*expit(-f),1e-12)
 recs=[]
 if steps:
  R=Ca[0][:,keep];pr=pairs(R,r)
  recs=[('quad',int(i),int(j)) for k,i in enumerate(keep) for j in keep[k:]]
  for _,i,j in sorted(pr,reverse=True)[:4]:
   i,j=int(keep[i]),int(keep[j])
   for mode in (0,1):
    U=(Ca[0],Ca[3])[mode];k=7;T=lattice(U[:,i],U[:,j],k)
    beta=inv(chol(T.T@(w[:,None]*T)+.5*np.eye(k*k)),T.T@r)
    z=T@beta;sd=float(z.std())
    if sd>1e-6:recs.append(('tensor',mode,i,j,k,beta,float(z.mean()),sd))
 # No candidate matrix needed if no initial root expansion requested.
 if steps and recs:
  Z=gram.matrix(Ca,recs);V=gram.matrix(Cb,recs);used=set()
  for step in range(steps):
   f=A@c;p=expit(f);r=ya-p;w=np.maximum(p*expit(-f),1e-12)
   H=chol(hessian(A,w,pen));cross=A.T@(w[:,None]*Z);Q=inv(H,cross)
   den=np.maximum(np.sum(w[:,None]*Z*Z,axis=0)+.5-np.sum(cross*Q,axis=0),.5*.999)
   h=Z.T@r;gain=h*h/den
   if used:gain[list(used)]=-np.inf
   best=None
   for j in np.argsort(-gain,kind='stable')[:4]:
    if not np.isfinite(gain[j]) or gain[j]<1e-7:continue
    alpha=h[j]/den[j];z0=np.r_[c-Q[:,j]*alpha,alpha]
    AA=np.column_stack([A,Z[:,j]]);BB=np.column_stack([B,V[:,j]]);pp=np.r_[pen,.5]
    # Warm start from existing solution if full Newton trial not descent.
    from .logistic import objective
    if objective(AA,ya,z0,pp)>objective(A,ya,c,pen):z0=np.r_[c,0.]
    L=extend(H,cross[:,j],float(np.sum(w*Z[:,j]**2)+.5))
    cc=fit(AA,ya,pp,z0,mode='pcg',pre=L);ll=loss(yb,BB@cc)
    if ll<before-.001*initial and (best is None or ll<best[0]):best=(ll,int(j),AA,BB,cc,pp)
   if best is None:break
   ll,j,A,B,c,pen=best;used.add(j);base.append(recs[j]);hist.append(dict(gain=before-ll,recipe=recs[j][0]));before=ll
 gram.active=base;gram.pairs=[(r[1],r[2]) for r in base if r[0]=='quad'];gram.qstart=len(base)-len(gram.pairs)
 # Logistic residual determines support of subsequent shape discovery.
 res=ya-expit(A@c);R=Ca[0];min_leaf=max(40,2*d)
 if split=='signal':
  T=SignalPartition(localcoords(Ca),res,matrix,depth=1,min_leaf=min_leaf,seed=s)
  if T.signals.get(0,{}).get('full_gain',0.)<.025*float(res@res):
   T=FastPartition(R,depth=1,min_leaf=min_leaf,residual=res)
 else:T=FastPartition(R,depth=1,min_leaf=min_leaf,residual=res)
 m=SimpleNamespace(grammar=gram,tree=T,cached_coords=C,cached_split=(A,B),audit=dict(a=a,b=b),snapshot=dict(spec=[]),diagnostics=dict(native_initial=True,axes=len(keep),history=hist,initial_cpu=time.process_time()-t))
 # reuse initial head at lam=.5 only if needed, same penalty and dictionary
 m.initial_head=c
 return m
