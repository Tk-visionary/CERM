"""One quantile pass per training array, cache heldout geometry.
Preserve interpolation conventions exactly."""
import numpy as np
from .basis import Geometry as G
class Geometry(G):
    def __init__(self,X,seed=0):
        self._V=None;self._Q=None
        self.X=np.asarray(X,float);self.n,self.d=self.X.shape
        p=np.linspace(0,1,129);q=np.quantile(X,np.r_[p,.05,.5,.95],axis=0)
        self.q=q[:129];q=q[129:]
        self.center=q[1];self.span=np.where(q[2]-q[0]>1e-12,q[2]-q[0],np.maximum(np.ptp(X,axis=0),1e-12))
        self.low=(q[0]-self.center)/self.span;self.cdf=[]
        for j in range(self.d):
            x,idx,c=np.unique(self.q[:,j],return_index=True,return_counts=True)
            self.cdf.append((x,(idx+(c-1)/2)/128))
        self.raw,self.rank=self.transform(self.X)

    def transform(self,V):
        if V is self._V:return self._Q
        Q=super().transform(V)
        self._V=V;self._Q=Q
        return Q
