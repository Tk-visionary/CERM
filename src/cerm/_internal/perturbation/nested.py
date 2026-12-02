import numpy as np


from .basis import lattice


def prolongation(k,d):
    assert k>=2 and d in (1,2)
    fine=2*k-1
    U=np.stack(np.meshgrid(*([np.linspace(0,1,fine)]*d),indexing='ij'),axis=-1).reshape(-1,d)
    P=lattice(U,k)
    ids=np.indices((fine,)*d).reshape(d,-1)
    new=np.flatnonzero(np.any(ids%2,axis=0))
    return P,new
