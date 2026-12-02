"""Hierarchical coordinate transfer. Construct finest nodal
design once; transform sufficient statistics, coefficients and
cross products, not full row-wise hierarchical dictionaries."""
from functools import lru_cache
import numpy as np
from scipy import sparse as sp
from . import basis as R
from . import nested as N
from .moments import gram,cross
@lru_cache(maxsize=64)
def mapping(dims,level,nr):
    k=(5,9,17)[level-1] if level else 1
    sizes=[k**d for d in dims] if level else []
    total=nr+sum(sizes)
    parts=[sp.vstack([sp.eye(nr,format='csr'),sp.csr_matrix((total-nr,nr))],format='csr')]
    ends=[]
    for l,jk in enumerate((5,9,17)[:level]):
        for j,d in enumerate(dims):
            U=np.stack(np.meshgrid(*([np.linspace(0,1,k)]*d),indexing='ij'),axis=-1).reshape(-1,d)
            T=R.lattice(U,jk)
            if l:
                _,new=N.prolongation((jk+1)//2,d);T=T[:,new]
            start=nr+sum(sizes[:j]);end=start+sizes[j]
            parts.append(sp.vstack([sp.csr_matrix((start,T.shape[1])),T,sp.csr_matrix((total-end,T.shape[1]))],format='csr'))
        ends.append(sum(a.shape[1] for a in parts)-nr)
    return sp.hstack(parts,format='csr'),tuple(ends)
def build(G,Q,spaces,level,region):
    if not level:return region
    k=(5,9,17)[level-1]
    return sp.hstack([region]+[R.lattice(G.unit(m,a,Q),k) for m,a in spaces],format='csr')
def pair(G,Q,spaces,level,R0,R1):
    T,ends=mapping(tuple(len(a) for _,a in spaces),level,R0.shape[1])
    return build(G,(G.raw,G.rank),spaces,level,R0),build(G,Q,spaces,level,R1),T,ends
def stats(A,F,T,r):
    H=gram(F);C=cross(A,F)
    return T.T@H@T,C@T,T.T@(F.T@r)
