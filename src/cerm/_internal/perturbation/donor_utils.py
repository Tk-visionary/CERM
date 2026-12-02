import numpy as np




from . import metric as M


from . import basis as R


def groups(V):
    if len(V)==0:return V,np.zeros(0,np.intp)
    # Lexsort, not structured np.unique(axis=0).
    if V.shape[1]==1:order=np.argsort(V[:,0],kind='stable')
    else:order=np.lexsort(tuple(V[:,j] for j in range(V.shape[1]-1,-1,-1)))
    W=V[order];first=np.r_[True,np.any(W[1:]!=W[:-1],axis=1)]
    U=np.ascontiguousarray(W[first]);inv=np.empty(len(V),np.intp)
    inv[order]=np.cumsum(first)-1
    return U,inv


def block(D,U):
    ds,ix=M.query(D.tree,U,64);result=[];recipes=[]
    rr=D.r[ix]
    for k in (8,16,32,64):
        kk=min(k,ds.shape[1]);w=M.weights(ds,kk);h=(w*rr[:,:kk]).sum(1);g=w.sum(1)
        damp=np.minimum(1.,D.caps[k]/np.maximum(ds[:,kk-1],1e-12))**2
        for lam in (.5,2.):
            p=h/(g+lam)*damp
            for amp in (.5,1.):
                result.append(amp*p);recipes.append(dict(kind='donor',mode=D.mode,axes=D.axes,k=k,lam=lam,amp=amp))
    return np.asarray(result),recipes
