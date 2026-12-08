"""Partition on heterogeneity of conditional residual-function correlations.
Only pilot columns are constructed for candidate directions, and only
the winning direction is evaluated on the full parent region.
"""
import numpy as np
from .solver import Partition
from .fast_initial_stats import splitmom

def recipes(d):
 out=[('one',)]
 for j in range(d):
  out.extend([('raw',j),('rank',j),('hinge',j,.5),('rawhinge',j,0.)])
 for i in range(d):
  for j in range(i,d):out.extend([('rawquad',i,j),('quad',i,j)])
 return out

class SignalPartition(Partition):
 def __init__(self,C,r,matrix,depth=2,min_leaf=40,seed=0,pilot=512):
  R=C[0];n,d=R.shape;self.children={};self.splits={};self.signals={}
  recs=recipes(d)
  rng=np.random.default_rng(seed+13502)
  def sub(ix):return tuple(z[ix] for z in C)
  def build(i,ix,lev):
   self.children[i]=()
   if lev>=depth or len(ix)<2*min_leaf:return
   p=np.sort(rng.choice(ix,min(pilot,len(ix)),replace=False))
   res=r[p];candidates=[]
   for j in range(d):
    # Use an exact midpoint of distinct observed pilot values.
    for z in np.unique(np.quantile(R[p,j],[.125,.25,.375,.5,.625,.75,.875])):
     m=R[p,j]<=z
     mmin=max(12,min_leaf*len(p)/len(ix))
     if m.sum()<mmin or (~m).sum()<mmin:continue
     candidates.append((j,float(z)))
   if not candidates:return
   C0=sub(p)
   from .fused_native import recipe_split
   fused=recipe_split(C0,res,recs,candidates)
   def reference():
    A=matrix(C0,recs);Q=A*A;E=A*res[:,None]
    return E,Q,E.sum(0),Q.sum(0)
   if fused is None:
    E,Q,h,v=reference()
    L,V=splitmom(R[p],E,Q,candidates)
   else:L,V,h,v=fused
   # Frozen-root fit of a scalar residual direction, independent
   # left/right coefficient versus same coefficient over whole region.
   # Include a small ridge penalty and avoid weak tiny-support columns.
   reg=.1
   gain=L*L/(V+reg)+(h-L)**2/(np.maximum(v-V,0.)+reg)-h*h/(v+reg)
   # Penalize noise at pilot size; don't split for negligible effects.
   flat=int(np.argmax(gain));best=float(gain.flat[flat]);tol=1e-10*max(1.,float(res@res))
   near=np.flatnonzero(gain.ravel()>=best-tol)
   if len(near)>1 or abs(best-max(.002*float(res@res),1e-10))<=tol:
    if fused is not None:E,Q,h,v=reference()
    B=np.asarray([R[p,j]<=z for j,z in candidates],dtype=float)
    L=B@E;V=B@Q;gain=L*L/(V+reg)+(h-L)**2/(np.maximum(v-V,0.)+reg)-h*h/(v+reg)
    flat=int(np.argmax(gain))
   c,k=np.unravel_index(flat,gain.shape)
   g=float(gain[c,k]);j,z=candidates[c]
   if g<max(.002*float(res@res),1e-10):return
   # Refine cut on full parent using just winning direction, with
   # feasible leaf sizes and bounded distance from pilot cutoff.
   s=R[ix,j];order=np.argsort(s,kind='stable');u=ix[order]
   phi=matrix(sub(u),[recs[k]])[:,0];e=phi*r[u];q=phi*phi
   h=np.cumsum(e);v=np.cumsum(q);N=len(u)
   cuts=np.arange(1,N)
   legal=(cuts>=min_leaf)&(N-cuts>=min_leaf)&(s[order][:-1]<s[order][1:])
   # Don't let a pilot-selected interaction jump to a different regime.
   mid=(s[order][:-1]+s[order][1:])*.5
   legal&=(abs(mid-z)<=.15)
   if not np.any(legal):return
   J=np.flatnonzero(legal)
   L=h[J];V=v[J]
   score=L*L/(V+reg)+(h[-1]-L)**2/(np.maximum(v[-1]-V,0.)+reg)-h[-1]**2/(v[-1]+reg)
   t=J[np.argmax(score)]
   cut=float(mid[t]);left=ix[s<=cut];right=ix[s>cut]
   if len(left)<min_leaf or len(right)<min_leaf:return
   l,b=2*i+1,2*i+2;self.children[i]=(l,b);self.splits[i]=(j,cut)
   self.signals[i]=dict(axis=j,cut=cut,recipe=list(recs[k]),pilot_gain=g,full_gain=float(np.max(score)))
   build(l,left,lev+1);build(b,right,lev+1)
  build(0,np.arange(n),0)
