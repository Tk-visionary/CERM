"""Linear-in-path-length membership and stable leaf grouping.
Same split thresholds, same leaf order and within-leaf row order.
"""
from pathlib import Path
import ctypes as C
import numpy as np
from . import packed as P
I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
J=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
from .native import Library
lib=Library("route.c")
lib.route.argtypes=[C.c_int64,C.c_int,D]+[I]*6;lib.route.restype=None
lib.groups.argtypes=[C.c_int64,C.c_int,I,J,J];lib.groups.restype=None
class Tree:
    def __init__(self,splits,choices):
        m=1+max([0]+[int(a) for s in splits for a in (s[0],s[3],s[4])]+[int(j) for j,_ in choices])
        self.axis=np.full(m,-1,np.int32);self.cut=np.zeros(m,np.int32)
        self.left=np.zeros(m,np.int32);self.right=np.zeros(m,np.int32);self.leaf=np.full(m,-1,np.int32)
        self.R=len(choices)
        for a,j,k,l,h in splits:
            self.axis[a]=j;self.cut[a]=k;self.left[a]=l;self.right[a]=h
        for r,(j,sel) in enumerate(choices):self.leaf[j]=r
    def membership(self,X):
        out=np.empty(len(X),np.int32);X=np.ascontiguousarray(X)
        lib.route(len(X),X.shape[1],X,self.axis,self.cut,self.left,self.right,self.leaf,out)
        return out
    def groups(self,ids):
        ptr=np.zeros(self.R+1,np.int64);order=np.empty(len(ids),np.int64)
        lib.groups(len(ids),self.R,ids,ptr,order)
        return ptr,order[:ptr[-1]]
def regional(G,Q,base):
    n=G.n;m=len(Q[1])
    if not base['regional']:return P.regional(G,Q,base)
    choices=base['slopes'];T=Tree(base['splits'],choices);R=T.R;q=max(1+len(a) for _,a in choices)
    a=T.membership(G.rank);b=T.membership(Q[1]);ia,oa=T.groups(a);ib,ob=T.groups(b)
    Z=2*G.rank-1;V=2*Q[1]-1;u=np.zeros((n,q));v=np.zeros((m,q))
    for r,(j,sel) in enumerate(choices):
        ix=oa[ia[r]:ia[r+1]];iy=ob[ib[r]:ib[r+1]];sel=np.asarray(sel,dtype=int)
        x=Z[ix][:,sel];mu=x.mean(0) if len(ix) else np.zeros(len(sel))
        u[ix,0]=1.;v[iy,0]=1.
        u[ix,1:1+len(sel)]=x-mu;v[iy,1:1+len(sel)]=V[iy][:,sel]-mu
    return a,u,b,v,R
def fit(G,y,V,rec):
    A,B,T,pen,p,Q=P.design(G,V,rec)
    a,z,b,v,R=regional(G,Q,rec['base'])
    H,h,C,D,g=P.stats(A,p,a,z,R,y);c,w=P.solve(H,h,C,D,g,T,pen)
    return y-P.predict(A,a,z,c,w),P.predict(B,b,v,c,w)
