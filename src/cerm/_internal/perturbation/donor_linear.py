import numpy as np


from scipy import sparse as sp


from scipy.linalg import cholesky,cho_solve,solve_triangular


from . import field as F,field_core as P


from . import donor as D


from . import metric as M


from .donor_utils import groups


from . import model as Base


from . import basis as E


class Linear(F.DonorLinear):
    def __init__(self,m):
        self.m=m;self.rec=None
    def matrix(self,n):
        if self.rec is None:return sp.csr_matrix((self.m,n))
        w=(self.w*self.scale[:,None])[self.inv];ix=self.ix[self.inv]
        return sp.csr_matrix((w.ravel(),ix.ravel(),np.arange(self.m+1)*ix.shape[1]),shape=(self.m,n))


def donor_select(G,r,V,e,seed,candidates):
    # Same candidate loop as Stage108, retain winner's geometry
    # and weights. No additional neighbor search for local screen.
    Q=G.transform(V);best=None;pred=np.zeros(len(e));bestscore=0.;linear=Linear(len(V))
    top=float(candidates[0][0]) if candidates else 0.
    if top<=.001*max(np.mean(r*r),1e-20):return best,pred,linear
    chosen=list(candidates[:2])
    if candidates:
        alt=next((z for z in candidates if z[2]==candidates[0][2] and z[1]!=candidates[0][1]),None)
        if alt is not None and alt not in chosen:chosen.append(alt)
    for _,mode,axes,_ in chosen:
        obj=D.Donor(G,r,seed,mode,axes)
        U,inv=groups(G.space(mode,axes,(1.,)*len(axes),Q))
        ds,ix=M.query(obj.tree,U,64);rr=r[ix]
        for k in (8,16,32,64):
            kk=min(k,ds.shape[1]);w=M.weights(ds,kk);h=(w*rr[:,:kk]).sum(1);g=w.sum(1)
            damp=np.minimum(1.,obj.caps[k]/np.maximum(ds[:,kk-1],1e-12))**2
            for lam in (.5,2.):
                z=h/(g+lam)*damp
                for amp in (.5,1.):
                    q=(amp*z)[inv];score=E.gain(q,e)
                    if score>bestscore:
                        bestscore=score;pred=q.copy()
                        best=dict(kind='donor',mode=obj.mode,axes=obj.axes,k=k,lam=lam,amp=amp)
                        linear.rec=best;linear.inv=inv;linear.ix=ix[:,:kk];linear.w=w
                        linear.scale=amp*damp/(g+lam)
    return best,pred,linear
