"""Exact dense-global/sparse-local complement moments for canonical patches."""
from collections import defaultdict
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import solve_triangular
from .linear_algebra import chol,inv
from .guarded_basis import penalty
from .moment_ledger import complement_blocks
from .moment_discovery import CompiledDictionary
from .shared_spaces217 import family_coordinates,support_indices
from .nested_render216 import NestedRenderer
from .fused_native import function,P,I,N


def node_plan(recs,d):
    """Only certified canonical unclipped hats; otherwise return None."""
    groups=defaultdict(list)
    for j,r in enumerate(recs):
        if r[0]=="proj":
            _,mode,w,kn,c,mu,sd=r;k=len(kn)
            if mode not in (0,1) or np.shape(c)!=(k,):return None
            i=np.flatnonzero(w)
            want=np.linspace(-1,1,k) if mode==0 else np.linspace(-2,2,k)
            if len(i)!=1 or w[i[0]]!=1 or np.shape(w)!=(d,) or not np.array_equal(kn,want):
                return None
            key=("axis",mode,int(i[0]))
        elif r[0]=="tensor":
            _,mode,a,b,k,c,mu,sd=r;key=("pair",mode,a,b)
            if not isinstance(k,(int,np.integer)) or np.shape(c)!=(k*k,) or not 0<=a<d or not 0<=b<d:return None
        else:return None
        if (mode not in (0,1) or not 2<=k<=17 or mu!=0. or not np.isfinite(sd)
                or sd<.125 or np.count_nonzero(c)!=1 or np.max(c)!=1.):
            return None
        i=int(np.argmax(c));groups[key,k].append((i,j,1./sd))
    plan=[]
    for (key,k),v in groups.items():
        a=k if key[0]=="axis" else k*k
        ix=np.full(a,-1,dtype=np.int32);weight=np.zeros(a)
        for i,j,w in v:
            if ix[i]>=0:return None
            ix[i]=j;weight[i]=w
        plan.append((key,k,ix,weight))
    return plan


def sparse_nodes(C,plan,q):
    rows=[];cols=[];vals=[]
    n=len(C[0])
    for key,k,mapping,weight in plan:
        t,u,_=family_coordinates(C,key)
        for i,w in support_indices(t,u,k):
            j=mapping[i];keep=(j>=0)&(w!=0)
            rows.append(np.flatnonzero(keep));cols.append(j[keep]);vals.append(w[keep]*weight[i[keep]])
    if not rows:return csr_matrix((n,q),dtype=float)
    return csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(n,q))


class LocalAccumulator:
    """One native row pass for dense global and exact sparse local blocks."""
    def __init__(self,g,plan,a,q):
        self.g=g;self.a=a;self.q=q;self.render=CompiledDictionary(g.active[:a],g.d,g.eval)
        self.tables=NestedRenderer(g).tables
        self.fn=function("nested_local217",[P,P,P,P,P,P,P,P,I,I,I,I,P,P,I,I,P,
                                             N,N,N,N,N,N,P,P,P,P,P])
        groups=[];maps=[];weights=[]
        off=0
        for key,k,ix,w in plan:
            kind,mode,i,*j=key
            coord=1+mode if kind=="axis" else (0 if mode==0 else 3)
            groups.append((coord,i,j[0] if j else -1,k,off));maps.extend(ix);weights.extend(w);off+=len(ix)
        self.groups=np.asarray(groups,dtype=np.int32).reshape(-1,5)
        self.mapping=np.asarray(maps,dtype=np.int32);self.weight=np.asarray(weights,dtype=float)
        if self.tables is None or self.render.enc is None or not 0<q<=64:self.fn=None
        self.plan=plan

    def accumulate(self,X,Y,C,D,H):
        X=np.ascontiguousarray(X,dtype=float);Y=np.ascontiguousarray(Y,dtype=float)
        if (X.ndim!=2 or X.shape[1]!=self.g.d or Y.ndim!=2 or len(X)!=len(Y)
                or not np.isfinite(X).all() or not np.isfinite(Y).all()
                or max(X.size,Y.size,len(X)*self.a)>=2**31
                or C.shape!=(self.q,self.a) or D.shape!=(self.q,self.q)
                or H.shape!=(self.q,Y.shape[1])
                or any(z.dtype!=np.float64 or not z.flags.c_contiguous or not z.flags.writeable for z in (C,D,H))):
            raise ValueError("invalid local moment buffers")
        if self.fn is None:
            U=self.g.coords(X);A=self.render(U);Z=sparse_nodes(U,self.plan,self.q)
            C+=Z.T@A;D+=(Z.T@Z).toarray();H+=Z.T@Y
            return A,Z.nnz
        a,par,coef=self.render.enc;A=np.empty((len(X),self.a));count=np.zeros(1)
        self.fn(X,Y,*self.tables,a,par,coef,self.groups,self.mapping,self.weight,
                len(X),self.g.d,self.a,self.q,Y.shape[1],len(self.groups),A,C,D,H,count)
        return A,int(count[0])


def split_solve(G,C,D,H,J):
    """Original ridge, via global elimination and local Schur block."""
    L=chol(G+np.diag(penalty(len(G))))
    W=solve_triangular(L,C,lower=True,check_finite=False)
    S=chol(D-W.T@W+.5*np.eye(len(D)))
    base=inv(L,H);z=inv(S,J-C.T@base)
    beta=base-inv(L,C@z)
    return np.vstack([beta,z])


def local_complement(basis,X,Y,ids,ledger,q,block=4096):
    t=time.process_time();g=basis.grammar;p=len(g.active);a=p-q
    if q<1 or a<1 or len(ids)!=ledger.rows:return None,dict(local_refit217="inapplicable")
    plan=node_plan(g.active[a:],g.d)
    if plan is None:return None,dict(local_refit217="unsupported")
    G,H=ledger.start(p,Y.shape[1])
    A=G[:a,:a].copy();C=np.ascontiguousarray(G[a:,:a]);D=G[a:,a:].copy()
    F=H[:a].copy();J=H[a:].copy();del G,H
    acc=LocalAccumulator(g,plan,a,q)
    nnz=0;n=0
    for xb,yb in complement_blocks(X,Y,ids,block):
        B,count=acc.accumulate(xb,yb,C,D,J)
        A+=B.T@B;F+=B.T@yb
        nnz+=count;n+=len(xb)
    C=C.T
    if n+len(ids)!=len(X):raise ValueError("local complement rows")
    try:z=split_solve(A,C,D,F,J)
    except np.linalg.LinAlgError:return None,dict(local_refit217="solver_failure")
    u,v=z[:a],z[a:];pen=penalty(p)
    gm=float(max(np.max(abs(A@u+C@v+pen[:a,None]*u-F)),
                 np.max(abs(C.T@u+D@v+pen[a:,None]*v-J))))
    scale=float(max(np.max(abs(F)),np.max(abs(J))))
    diag=dict(local_refit217="converged",global_columns=a,local_columns=q,
              local_nonzeros=nnz,local_density=nnz/max(1,n*q),
              local_refit_cpu=time.process_time()-t,local_native=acc.fn is not None)
    if not np.isfinite(z).all() or not np.isfinite(gm) or gm>1e-7+1e-9*scale:
        diag["local_refit217"]="certificate_failure";return None,diag
    return (np.ascontiguousarray(z),gm,scale),diag
