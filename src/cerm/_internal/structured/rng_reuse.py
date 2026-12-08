"""Generate only used directions, while consuming the original RNG draws."""
import numpy as np
def directions_only(rng,d,m,dirs,skip=0):
 W=np.zeros((d,m));counts=(1,2,3,d);scales=(.5,1.,2.,4.,8.)
 cdf=np.cumsum([.12,.24,.28,.24,.12]);cdf/=cdf[-1]
 for j in range(m):
  for side in (0,1):
   keep=side==0 and j>=skip
   if rng.random()<.45 and dirs:
    k=int(rng.integers(len(dirs)));perturb=rng.random()<.5
    v=rng.normal(0,.2,d) if perturb else None
    if keep:
     z=dirs[k].copy()
     if perturb:z+=v
   else:
    ix=rng.choice(d,min(d,counts[int(rng.integers(4))]),replace=False);v=rng.normal(size=len(ix))
    if keep:z=np.zeros(d);z[ix]=v
   u=rng.random()
   if keep:W[:,j]=z/max(np.linalg.norm(z),1e-12)*scales[int(np.searchsorted(cdf,u,side='right'))]
 return W
