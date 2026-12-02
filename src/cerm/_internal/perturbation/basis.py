import numpy as np


from scipy import sparse as sp


from scipy.linalg import cho_factor,cho_solve


from scipy.sparse.linalg import spsolve,cg,LinearOperator


from . import reference_screen as F


class Geometry:
    def __init__(self,X,seed=0):
        self.X=np.asarray(X,float);self.n,self.d=self.X.shape
        # Single quantile construction feeds raw/rank and additive knots.
        p=np.linspace(0,1,129);self.q=np.quantile(X,p,axis=0)
        q=np.quantile(X,[.05,.5,.95],axis=0)
        self.center=q[1];self.span=np.where(q[2]-q[0]>1e-12,q[2]-q[0],np.maximum(np.ptp(X,axis=0),1e-12))
        self.low=(q[0]-self.center)/self.span;self.cdf=[]
        for j in range(self.d):
            x,idx,c=np.unique(self.q[:,j],return_index=True,return_counts=True)
            self.cdf.append((x,(idx+(c-1)/2)/128))
        self.raw,self.rank=self.transform(self.X)
    def transform(self,V):
        Z=np.column_stack([np.interp(V[:,j],x,p) for j,(x,p) in enumerate(self.cdf)])
        return (V-self.center)/self.span,Z
    def space(self,mode,axes,scale,V=None):
        Z=(self.raw,self.rank) if V is None else V
        return np.ascontiguousarray(Z[mode][:,axes]*np.asarray(scale))
    def unit(self,mode,axes,Q=None):
        Z=(self.raw,self.rank) if Q is None else Q
        return np.clip(Z[mode][:,axes]-(self.low[list(axes)] if mode==0 else 0.),0,1)
    def additive(self,V,Q,mode,k=9):
        n=len(V);d=self.d;cols=[np.zeros((n,1),np.int32)];vals=[np.ones((n,1))]
        for j in range(d):
            if mode==0:
                # Quantile knots in original value space; collapse ties.
                knots,idx=np.unique(self.q[::128//(k-1),j],return_index=True)
                z=np.interp(V[:,j],knots,idx.astype(float))
            else:z=Q[1][:,j]*(k-1)
            lo=np.minimum(z.astype(np.int32),k-2);a=z-lo
            cols.append(1+j*k+np.column_stack((lo,lo+1)))
            vals.append(np.column_stack((1-a,a)))
        c=np.concatenate(cols,axis=1);v=np.concatenate(vals,axis=1)
        A=sp.csr_matrix((v.ravel(),c.ravel(),np.arange(n+1,dtype=np.int64)*c.shape[1]),shape=(n,1+d*k));A.eliminate_zeros()
        return A


def lattice(U,k):
    """Continuous multilinear hat dictionary, at most 2^p entries/row."""
    n,d=U.shape;z=np.clip(U,0,1)*(k-1);i=np.minimum(z.astype(np.int32),k-2);a=z-i
    if d==1:
        c=np.column_stack([i[:,0],i[:,0]+1]);v=np.column_stack([1-a[:,0],a[:,0]])
    elif d==2:
        u,vv=i.T;s,t=a.T
        c=np.column_stack([u*k+vv,u*k+vv+1,(u+1)*k+vv,(u+1)*k+vv+1])
        v=np.column_stack([(1-s)*(1-t),(1-s)*t,s*(1-t),s*t])
    else:raise ValueError(d)
    A=sp.csr_matrix((v.ravel(),c.ravel(),np.arange(n+1,dtype=np.int64)*c.shape[1]),shape=(n,k**d));A.eliminate_zeros()
    return A


def gain(p,e):
    u=2*e*p-p*p
    return float(u.mean()-.5*u.std()/np.sqrt(len(e))-.001*np.mean(e*e))
