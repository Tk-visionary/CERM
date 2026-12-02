"""Joint adaptive local perturbations with parent coefficient
re-optimization, using local Schur elimination. Fixed-parent
screening is heuristic; no claim to select exhaustive best.
Exact simultaneous solve for each finalist and outer refit."""
import ctypes as C
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.linalg import cholesky,cho_solve,solve_triangular
from . import packed as P
from . import local_native as N
from . import model as M
from . import basis as R
from . import field as F
I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
J=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
from .native import Library
lib=Library("local_cross.c")
lib.cross.argtypes=[C.c_int64,C.c_int,C.c_int,J,I,D,D,D];lib.cross.restype=None

def pack_core(G,V,rec):
    A,B,P0,pen,p,Q=P.design(G,V,rec)
    a,z,b,v,L=N.regional(G,Q,rec['base'])
    q=z.shape[1]
    if L:
        # Old regional functions remain unchanged as part of
        # the bounded global core; new disjoint local blocks
        # can overlap them. Padded old columns penalized at2.
        def add(A,ids,z):
            ix,va=A
            j=p+np.maximum(ids,0)[:,None]*q+np.arange(q)
            return np.ascontiguousarray(np.column_stack([ix,j]),np.int32),np.ascontiguousarray(np.column_stack([va,z]))
        A=add(A,a,z);B=add(B,b,v)
        P0=sp.block_diag([P0,sp.eye(L*q,format='csr')],format='csr')
        pen=np.r_[pen,np.full(L*q,2.)];p+=L*q
    return A,B,P0,pen,p

def mv(A,c):
    # No extra regional term for this packed core.
    ix,v=A
    return P.predict(A,np.full(len(ix),-1,np.int32),np.zeros((len(ix),0)),c,np.zeros((0,0)))

class Core:
    def __init__(self,G,y,V,rec):
        self.A,self.V,self.P,self.pen,self.p=pack_core(G,V,rec);n=len(y)
        H,h,*_=P.stats(self.A,self.p,np.full(n,-1,np.int32),np.zeros((n,0)),0,y)
        self.H=self.P.T@H@self.P;self.H.flat[::len(self.H)+1]+=self.pen
        self.h=self.P.T@h
        self.factor=cholesky(self.H,lower=True,check_finite=False)
        self.c=cho_solve((self.factor,True),self.h,check_finite=False)
        self.r=y-mv(self.A,self.P@self.c);self.pred=mv(self.V,self.P@self.c)
        self.cache={}
    def block(self,L):
        key=id(L)
        if key not in self.cache:
            ix,v=self.A;z=np.ascontiguousarray(L.A);B=np.zeros((self.p,z.shape[1]))
            lib.cross(len(L.ix),ix.shape[1],z.shape[1],np.ascontiguousarray(L.ix,np.int64),ix,v,z,B)
            self.cache[key]=np.ascontiguousarray(self.P.T@B)
        return self.cache[key]
    def solve(self,ls,kind,lam):
        # Eliminate local blocks and refit original parent.
        # Global RHS includes parent optimality (not just
        # assuming residual is exact). Direct objective solve.
        T=[];u=[];factors=[];cross=[];g=[]
        for L in ls:
            q=L.width(kind);B=self.block(L)[:,:q];D=L.D[:q,:q]+lam*np.eye(q)
            # RHS for a perturbation around core optimum
            h=L.A[:,:q].T@self.r[L.ix]
            C=cholesky(D,lower=True,check_finite=False)
            T.append(solve_triangular(C,B.T,lower=True,check_finite=False))
            u.append(solve_triangular(C,h,lower=True,check_finite=False))
            factors.append(C);cross.append(B);g.append(h)
        W=np.vstack(T);v=np.concatenate(u)
        S=self.H-W.T@W
        dc=cho_solve((cholesky(S,lower=True,check_finite=False),True),-W.T@v,check_finite=False)
        dr=mv(self.A,self.P@dc);dp=mv(self.V,self.P@dc)
        for L,B,C,h in zip(ls,cross,factors,g):
            q=len(h);b=cho_solve((C,True),h-B.T@dc,check_finite=False)
            dr[L.ix]+=L.A[:,:q]@b;dp[L.iy]+=L.V[:,:q]@b
        return self.r-dr,self.pred+dp

def select(G,y,V,v,rec,p,r,seed,donor_rec,donor_pred,maximum=256,finalists=2,kinds=('affine','rich')):
    e=v-p-donor_pred
    if G.d>32 or G.n<256:return None,p,r,dict(skipped='size')
    splits,st=F.tree(G,r,seed,maximum)
    if len(splits)<3:return None,p,r,dict(st,skipped='no tree')
    D=F.DonorLinear(G,r,V,seed,donor_rec)
    np.testing.assert_allclose(D.apply(r),donor_pred,atol=1e-10,rtol=1e-10)
    bank=F.Field(G,V,r,splits)
    levels=tuple(k for k in (16,64,256) if k<=maximum)
    rows=bank.screen(e,D,levels,kinds)
    st.update(screened=[list(x) for x in rows],built_leaves=len(bank.cache))
    # Retain one or two different structures, even if a
    # different penalty on the same tree ranks second.
    seen=set();short=[]
    for row in rows:
        score,n,kind,lam=row
        if score<=0:break
        if (n,kind) in seen:continue
        short.append(row);seen.add((n,kind))
        if len(short)>=finalists:break
    if not short:return None,p,r,dict(st,joint=[],selected=0)
    core=Core(G,y,V,rec)
    np.testing.assert_allclose(core.pred,p,atol=1e-8,rtol=1e-9)
    best=(0.,None,p,r);logs=[]
    for _,n,kind,lam in short:
        rr,pp=core.solve(bank.blocks(n,kind),kind,lam)
        d=pp-p+D.apply(rr)-donor_pred
        score=R.gain(d,e);logs.append([score,n,kind,lam])
        if score>best[0]:best=(score,bank.recipe(n,kind,lam),pp,rr)
    st.update(joint=logs,selected=0 if best[1] is None else best[1]['leaves'])
    return best[1],best[2],best[3],st

def fit(G,y,V,rec,local):
    if local is None:return M.fit(G,y,V,rec)
    core=Core(G,y,V,rec)
    Q=G.transform(V);a=F.partition(G.rank,local['splits']);b=F.partition(Q[1],local['splits'])
    X=F.coordinates((G.raw,G.rank));Z=F.coordinates(Q);ls=[]
    for j,terms in local['terms']:
        ls.append(F.Leaf(X,Z,a[j],b[j],core.r,G.d,terms=terms,affine=1+len(terms)))
    return core.solve(ls,'rich',local['lam'])
