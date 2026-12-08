"""Conditional candidate Gram cache.

Keep only within-group Grams and active-to-candidate Cholesky rows.
No candidate-to-candidate cross blocks until one group becomes active.
All currently eligible block gains are exact on the pilot, up to roundoff.
"""
import numpy as np
from scipy.linalg import cholesky,solve_triangular
from collections import defaultdict

class LazyGram:
    def __init__(self,base,y,groups,lam,intercept=True,packed=None):
        self.groups=groups;self.lam=lam;self.P=np.ascontiguousarray(np.column_stack(groups)) if packed is None else packed
        self.offset=np.r_[0,np.cumsum([p.shape[1] for p in groups])]
        k=base.shape[1]
        pen=np.full(k,lam)
        if k and intercept:pen[0]=max(lam*1e-6,1e-9)
        L=cholesky(base.T@base+np.diag(pen),lower=True,check_finite=False)
        t=solve_triangular(L,base.T@y,lower=True,check_finite=False)
        self.W=solve_triangular(L,base.T@self.P,lower=True,check_finite=False)
        self.r=self.P.T@y-self.W.T@t
        self.d=np.sum(self.P*self.P,axis=0)+lam
        self.work=k*self.P.shape[1]
        self.width=k
        self.active=set()
        self.blocks={}
        self.bywidth=defaultdict(list)
        for j,P in enumerate(groups):
            q=P.shape[1]
            self.bywidth[q].append(j)
            if q>1:self.blocks[j]=P.T@P+lam*np.eye(q)
        self.idx={q:np.array([np.arange(self.offset[j],self.offset[j+1]) for j in js]) for q,js in self.bywidth.items()}
    def scores(self,available,cap):
        out=[]
        for q,js in self.bywidth.items():
            if self.width+q>cap:continue
            take=[i for i,j in enumerate(js) if j in available]
            if not take:continue
            ix=self.idx[q][take]
            if q==1:
                I=ix[:,0];S=np.maximum(self.d[I]-np.einsum('ij,ij->j',self.W[:,I],self.W[:,I]),self.lam*.999)
                score=self.r[I]**2/S
            else:
                W=self.W[:,ix].transpose(1,0,2)
                S=np.stack([self.blocks[js[i]] for i in take])-W.transpose(0,2,1)@W
                S=(S+S.transpose(0,2,1))*.5
                r=self.r[ix]
                score=np.einsum('ij,ij->i',r,np.linalg.solve(S,r[...,None])[...,0])
            out.extend((float(g),js[i]) for i,g in zip(take,score))
        return out
    def accept(self,j):
        I=slice(self.offset[j],self.offset[j+1]);Z=self.groups[j];q=Z.shape[1]
        Wj=self.W[:,I]
        H=Z.T@Z+self.lam*np.eye(q)-Wj.T@Wj;H=(H+H.T)*.5
        L=cholesky(H,lower=True,check_finite=False)
        C=Z.T@self.P-Wj.T@self.W
        new=solve_triangular(L,C,lower=True,check_finite=False)
        rr=solve_triangular(L,self.r[I],lower=True,check_finite=False)
        self.r=self.r-new.T@rr
        self.W=np.vstack((self.W,new))
        self.width+=q;self.active.add(j);self.work+=q*self.P.shape[1]
