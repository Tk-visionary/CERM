from itertools import combinations


import numpy as np


from scipy.spatial import cKDTree


from sklearn.preprocessing import QuantileTransformer


KS=(8,16,32,64)


SHRINK=(.5,2.,8.)


CAP=1536


def query(tree,V,k,own=None):
    k=min(k,tree.n-(own is not None))
    if k<1:raise ValueError('too few donors')
    m=k+(own is not None);ds,ix=tree.query(V,k=m)
    ds=np.asarray(ds).reshape(len(V),m);ix=np.asarray(ix).reshape(len(V),m)
    if own is not None:
        # Duplicate coordinates may place own row anywhere or
        # omit it from the returned tie set. Always exclude self.
        order=np.argsort(ix==own[:,None],axis=1,kind='stable')[:,:k]
        ds=np.take_along_axis(ds,order,axis=1)
        ix=np.take_along_axis(ix,order,axis=1)
        assert not np.any(ix==own[:,None])
    return ds,ix


def weights(ds,k):
    D=ds[:,:k];h=np.maximum(D[:,-1:],1e-6)
    return np.exp(-2*(D/h)**2)


def mean_delta(ds,ix,r,k,lam,cap=None):
    k=min(k,ds.shape[1]);w=weights(ds,k)
    out=(w*r[ix[:,:k]]).sum(1)/(w.sum(1)+lam)
    if cap is not None:out*=np.minimum(1.,cap/np.maximum(ds[:,k-1],1e-12))**2
    return out
