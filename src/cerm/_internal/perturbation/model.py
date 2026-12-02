import numpy as np


from scipy import sparse as sp


from scipy.linalg import cholesky,cho_solve,solve_triangular


from . import projection as P


from . import coupled as C


from . import fine as F


from .moments import gram,cross


from .projection import projected


def select(G,y,V,v,seed):
    base,p,r,candidates,st,state=C.select(G,y,V,v,seed,return_state=True)
    rec,p,r,pst=extend(G,y,V,v,base,p,r,seed,state)
    return rec,p,r,candidates,dict(base=st,projection=pst)


def extend(G,y,V,v,base,p,r,seed,state):
    blocks,st=P.propose(G,r,seed,target=y)
    rec=dict(base=base,blocks=[],lam=10.)
    if not blocks:return rec,p,r,st
    A,B,L,C,D,Phi=[state[k] for k in ('A','B','L','C','D','Phi')]
    # Keep fine coordinates all the way through projection selection.
    # Full selected Cholesky remains in hierarchical coordinates.
    m=A.shape[1];k=Phi.shape[1]
    E,V0=projected(G,V,blocks)
    X=cross(A,E)
    if k:
        Z=Phi.T@cross(C,E)
        L0=np.zeros((m+k,m+k));L0[:m,:m]=L;L0[m:,:m]=state['T'].T;L0[m:,m:]=state['F']
        X=np.vstack([X,Z])
    else:L0=L
    T=solve_triangular(L0,X,lower=True,check_finite=False)
    H=gram(E)-T.T@T;H=(H+H.T)*.5;h=E.T@r
    best=(0.,rec,p,r);logs=[]
    for lam in (1.,10.):
        K=H.copy();K.flat[::len(K)+1]+=lam
        Ls=cholesky(K,lower=True,check_finite=False)
        u=solve_triangular(Ls,h,lower=True,check_finite=False)
        for count in (1,2,4):
            count=min(count,len(blocks));end=count*17
            z=solve_triangular(Ls[:end,:end].T,u[:end],lower=False,check_finite=False)
            dc=solve_triangular(L0.T,T[:,:end]@z,lower=False,check_finite=False)
            delta=V0[:,:end]@z-B@dc[:m]
            if k:
                w=Phi@dc[m:];delta-=D@w
            gain=P.R.gain(delta,v-p)
            logs.append(dict(blocks=count,lam=lam,gain=gain))
            if gain>best[0]:
                res=r-E[:,:end]@z+A@dc[:m]
                if k:res+=C@w
                best=(gain,dict(base=base,blocks=blocks[:count],lam=lam),p+delta,res)
    st.update(logs=logs,selected=len(best[1]['blocks']),engine='fine_factor')
    return best[1],best[2],best[3],st


def fit(G,y,V,rec):
    base=rec['base'];Q=G.transform(V)
    A=G.additive(G.X,(G.raw,G.rank),base['mode']);B=G.additive(V,Q,base['mode'])
    if base['regional']:R0,R1=C.regional(G,Q,base['splits'],base['slopes'])
    else:R0,R1=sp.csr_matrix((G.n,0)),sp.csr_matrix((len(V),0))
    X,Z,T,ends=F.pair(G,Q,base['spaces'],base['level'],R0,R1)
    E,H=projected(G,V,rec['blocks'])
    AA=sp.hstack([A,X,E],format='csr');BB=sp.hstack([B,Z,H],format='csr')
    P0=sp.block_diag([sp.eye(A.shape[1],format='csr'),T,sp.eye(E.shape[1],format='csr')],format='csr')
    pen=np.r_[0.,np.full(A.shape[1]-1,base['alpha']),np.full(R0.shape[1],2.),np.full(T.shape[1]-R0.shape[1],base['lam']),np.full(E.shape[1],rec['lam'])]
    K=P0.T@gram(AA)@P0;K.flat[::len(K)+1]+=pen
    c=cho_solve((cholesky(K,lower=True,check_finite=False),True),P0.T@(AA.T@y),check_finite=False)
    z=P0@c
    return y-AA@z,BB@z
