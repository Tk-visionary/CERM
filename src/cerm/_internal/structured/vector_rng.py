import numpy as np
def draw(rng,d,m,dirs):
 W=rng.normal(size=(d,m));sizes=np.minimum(d,rng.choice(np.array([1,2,3,d]),size=m))
 order=np.argsort(rng.random((d,m)),axis=0);rank=np.argsort(order,axis=0)
 W*=rank<sizes[None,:]
 if dirs:
  mask=rng.random(m)<.45;ids=rng.integers(len(dirs),size=m);Z=np.asarray(dirs)[ids].T
  Z+=rng.normal(0,.2,(d,m))*(rng.random(m)<.5)[None,:]
  W[:,mask]=Z[:,mask]
 W/=np.maximum(np.linalg.norm(W,axis=0),1e-12)
 return W
