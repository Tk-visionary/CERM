"""One-pass routed means and active local basis. No per-region
row scans or per-region Python array creation. Regional sums
may have different rounding order from NumPy."""
import ctypes as C
from pathlib import Path
import numpy as np
from .route import Tree
from . import packed as P
from . import model as M
I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
J=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
from .native import Library
lib=Library("local_region.c")
lib.means.argtypes=[C.c_int64,C.c_int,C.c_int,C.c_int,I,I,D,D,J];lib.means.restype=None
lib.basis.argtypes=[C.c_int64,C.c_int,C.c_int,I,I,D,D,D];lib.basis.restype=None
def regional(G,Q,base):
    if not base['regional']:return P.regional(G,Q,base)
    choices=base['slopes'];T=Tree(base['splits'],choices);R=len(choices)
    q=max(1+len(a) for _,a in choices)
    axes=np.full((R,q),-1,np.int32)
    for j,(_,a) in enumerate(choices):axes[j,1:1+len(a)]=a
    X=np.ascontiguousarray(G.rank);V=np.ascontiguousarray(Q[1])
    a=T.membership(X);b=T.membership(V)
    mu=np.zeros((R,q));cnt=np.zeros(R,np.int64)
    lib.means(len(X),X.shape[1],q,R,a,axes,X,mu,cnt)
    u=np.zeros((len(X),q));v=np.zeros((len(V),q))
    lib.basis(len(X),X.shape[1],q,a,axes,X,mu,u)
    lib.basis(len(V),V.shape[1],q,b,axes,V,mu,v)
    return a,u,b,v,R
def fit(G,y,V,rec):
    A,B,T,pen,p,Q=P.design(G,V,rec)
    a,z,b,v,R=regional(G,Q,rec['base'])
    H,h,C,D,g=P.stats(A,p,a,z,R,y);c,w=P.solve(H,h,C,D,g,T,pen)
    return y-P.predict(A,a,z,c,w),P.predict(B,b,v,c,w)
