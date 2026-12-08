"""Exact initial-basis compiler shortcuts. Do not fit unusable
candidate dictionaries or an unused regression head. Numeric data."""
import numpy as np, time
from .growth import Recipes,GrowingGram,prepare as reference
from scipy.linalg import cholesky,cho_solve

def prepare(X,Y,a,b,seed,mode='lazy',return_coords=True,**kw):
 d=X.shape[1];base=[('one',)]+[('raw',j) for j in range(d)]+[('rank',j) for j in range(d)]+[('hinge',j,.5) for j in range(d)]
 cap=max(len(base),min(128,1+9*d))
 if mode!='lazy' or cap>len(base):
  if mode=='lazy':
   from .growth_fast import prepare as fast
   return fast(X,Y,a,b,seed,mode=mode,return_coords=return_coords,**kw)
  return reference(X,Y,a,b,seed,mode=mode,return_coords=return_coords,**kw)
 t=time.perf_counter();g=Recipes(X[a]);C=g.coords(X)
 g.active=base;g.pairs=[];g.qstart=len(base)
 A=g.matrix(tuple(z[a] for z in C),base);B=g.matrix(tuple(z[b] for z in C),base)
 G=GrowingGram(A,Y[a],.1,cap)
 H,h,c=G.stats();roots=[]
 for lam in (.003,.03,.3,3.):
  pen=np.full(len(h),lam);pen[0]=max(lam*1e-6,1e-9)
  z=cho_solve((cholesky((H+H.T)*.5+np.diag(pen),lower=True,check_finite=False),True),h,check_finite=False)
  e=Y[b]-B@z;roots.append((float(e@e),lam,z))
 _,lam,z=min(roots,key=lambda t:t[0]);F=np.empty((len(X),len(h)));F[a]=A;F[b]=B
 loss=float(np.sum((Y[b]-B@G.beta)**2))
 diag=dict(pilot_rows=min(768,len(a)),base_width=len(base),pool_groups=0,pool_width=len(base),full_trials=0,screen_trials=0,rejected=0,materialized_width=len(base),active_width=len(h),gram_pairs=G.work,accepted=[],initial_val=loss,final_growth_val=loss,growth_s=0.,pool_s=time.perf_counter()-t,pilot_cross_pairs=0,skipped_unreachable_pool=True)
 out=(g,C[0],F,(H,h,c),None,lam,z,diag)
 return (*out,C) if return_coords else out
