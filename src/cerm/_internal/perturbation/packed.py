"""Implicit active basis entries, partition-local normal blocks.
No CSR matrix, no all-region Gram. Joint ridge solve in original
hierarchical coordinates with local elimination first.
"""
from pathlib import Path
import ctypes as C
import numpy as np
from scipy import sparse as sp
from scipy.linalg import cholesky,cho_solve
from . import fine as F
from . import region as R
from .projection import coord
I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
from .native import Library
lib=Library("packed.c")
lib.moments.argtypes=[C.c_int64]+[C.c_int]*4+[I,D,I,D,D]+[D]*5
lib.moments.restype=None
lib.predict.argtypes=[C.c_int64,C.c_int,C.c_int,I,D,I,D,D,D,D];lib.predict.restype=None

def hat(t,k,offset=0):
    z=np.clip(t,0,1)*(k-1);i=np.minimum(z.astype(np.int32),k-2);a=z-i
    if t.shape[1]==1:
        ix=np.column_stack([i[:,0],i[:,0]+1]);v=np.column_stack([1-a[:,0],a[:,0]])
    else:
        u,w=i.T;s,t=a.T
        ix=np.column_stack([u*k+w,u*k+w+1,(u+1)*k+w,(u+1)*k+w+1])
        v=np.column_stack([(1-s)*(1-t),(1-s)*t,s*(1-t),s*t])
    return ix+offset,v

def design(G,V,rec):
    """Exact same per-row entries as Stage107, in global column
    order. O(n*s) packed storage; no sparse matrix assembly."""
    Q=(G.raw,G.rank);QV=G.transform(V);base=rec['base'];n=G.n;m=len(V);d=G.d
    level=base['level'];spaces=base['spaces'] if level else [];k=(5,9,17)[level-1] if level else 1
    s=1+2*d+sum(2**len(a) for _,a in spaces)+2*len(rec['blocks'])
    ai=np.empty((n,s),np.int32);av=np.empty((n,s));bi=np.empty((m,s),np.int32);bv=np.empty((m,s))
    ai[:,0]=bi[:,0]=0;av[:,0]=bv[:,0]=1.
    pos=1;off=1
    for j in range(d):
        if base['mode']==0:
            knots,idx=np.unique(G.q[::16,j],return_index=True)
            x=np.interp(G.X[:,j],knots,idx.astype(float));v=np.interp(V[:,j],knots,idx.astype(float))
        else:x=Q[1][:,j]*8;v=QV[1][:,j]*8
        for z,ii,vv in ((x,ai,av),(v,bi,bv)):
            lo=np.minimum(z.astype(np.int32),7);a=z-lo
            ii[:,pos]=off+lo;ii[:,pos+1]=off+lo+1
            vv[:,pos]=1-a;vv[:,pos+1]=a
        pos+=2;off+=9
    pa=off
    for mode,axes in spaces:
        width=2**len(axes)
        for q,ii,vv in ((Q,ai,av),(QV,bi,bv)):
            j,v=hat(G.unit(mode,axes,q),k,off);ii[:,pos:pos+width]=j;vv[:,pos:pos+width]=v
        off+=k**len(axes);pos+=width
    T,_=F.mapping(tuple(len(a) for _,a in spaces),level,0)
    projpen=[]
    Z={};ZV={}
    for b in rec['blocks']:
        mode=b['mode'];w=np.asarray(b['direction']);k=b['k']
        if mode not in Z:
            Z[mode]=coord(G,mode)
            ZV[mode]=np.clip(QV[0],-3.,3.) if mode==0 else 2*QV[1]-1
        x=Z[mode]@w;q=ZV[mode]@w
        knots,ids=np.unique(np.quantile(x,np.linspace(0,1,k)),return_index=True)
        if len(knots)==1:tx=np.full(n,.5);tq=np.full(m,.5)
        else:tx=np.interp(x,knots,ids/(k-1));tq=np.interp(q,knots,ids/(k-1))
        for t,ii,vv in ((tx,ai,av),(tq,bi,bv)):
            j,v=hat(t[:,None],k,off);ii[:,pos:pos+2]=j;vv[:,pos:pos+2]=v
        off+=k;pos+=2;projpen.extend([rec['lam']]*k)
    P=sp.block_diag([sp.eye(pa,format='csr'),T,sp.eye(len(projpen),format='csr')],format='csr')
    pen=np.r_[0.,np.full(pa-1,base['alpha']),np.full(T.shape[1],base['lam']),projpen]
    assert P.shape[0]==off and pos==s
    return (ai,av),(bi,bv),P,pen,off,QV

def regional(G,Q,base):
    n=G.n;m=len(Q[1])
    if not base['regional']:
        return np.full(n,-1,np.int32),np.zeros((n,0)),np.full(m,-1,np.int32),np.zeros((m,0)),0
    choices=base['slopes'];R0=len(choices);q=max(1+len(a) for _,a in choices)
    rid=R.membership(G.rank,base['splits']);vid=R.membership(Q[1],base['splits'])
    Z=2*G.rank-1;V=2*Q[1]-1
    a=np.full(n,-1,np.int32);b=np.full(m,-1,np.int32);u=np.zeros((n,q));v=np.zeros((m,q))
    for r,(j,sel) in enumerate(choices):
        ix=np.flatnonzero(rid==j);iy=np.flatnonzero(vid==j);sel=np.asarray(sel,dtype=int)
        mu=Z[ix][:,sel].mean(0) if len(ix) else np.zeros(len(sel))
        a[ix]=r;b[iy]=r;u[ix,0]=1.;v[iy,0]=1.
        u[ix,1:1+len(sel)]=Z[ix][:,sel]-mu;v[iy,1:1+len(sel)]=V[iy][:,sel]-mu
    return a,u,b,v,R0

def stats(A,p,region,z,R0,y):
    ix,v=A;q=z.shape[1]
    H=np.zeros((p,p));h=np.zeros(p);B=np.zeros((R0,p,q));D0=np.zeros((R0,q,q));g=np.zeros((R0,q))
    lib.moments(len(y),p,ix.shape[1],R0,q,ix,v,region,z,np.ascontiguousarray(y),H,h,B,D0,g)
    return H,h,B,D0,g

def solve(H,h,B,D0,g,P,pen,local_pen=2.):
    # Fine -> hierarchical transport of global moments only.
    H=P.T@H@P;h=P.T@h;H.flat[::len(H)+1]+=pen
    R0,_,q=B.shape
    if not R0:
        c=cho_solve((cholesky(H,lower=True,check_finite=False),True),h,check_finite=False)
        return P@c,np.zeros((0,q))
    # Transfer local/global cross blocks, factor each small leaf.
    Bt=np.asarray(P.T@B.transpose(1,0,2).reshape(B.shape[1],-1)).reshape(len(H),R0,q).transpose(1,0,2)
    D0=D0+local_pen*np.eye(q)[None,:,:]
    L=np.linalg.cholesky(D0)
    T=np.linalg.solve(L,Bt.transpose(0,2,1))
    u=np.linalg.solve(L,g[...,None])[...,0]
    W=T.reshape(-1,len(H));h=h-W.T@u.ravel();H=H-W.T@W
    c=cho_solve((cholesky(H,lower=True,check_finite=False),True),h,check_finite=False)
    b=np.linalg.solve(L.transpose(0,2,1),(u-np.einsum('rqp,p->rq',T,c))[...,None])[...,0]
    return P@c,np.ascontiguousarray(b)

def predict(A,region,z,c,b):
    ix,v=A;out=np.empty(len(ix));lib.predict(len(ix),ix.shape[1],z.shape[1],ix,v,region,z,np.ascontiguousarray(c),np.ascontiguousarray(b),out)
    return out
def fit(G,y,V,rec):
    A,B,P,pen,p,Q=design(G,V,rec)
    a,z,b,v,R0=regional(G,Q,rec['base'])
    H,h,C,D,g=stats(A,p,a,z,R0,y);c,w=solve(H,h,C,D,g,P,pen)
    return y-predict(A,a,z,c,w),predict(B,b,v,c,w)
