"""Guarded multiclass local basis synthesis with existing portable vspan recipes.

All basis discovery uses only the inner training rows. Selection is
conditional on the already fitted outer training input adapter.
Only selected dictionaries receive a full joint coefficient refit.
"""
import numpy as np
from scipy.linalg import svd, solve_triangular
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax, logsumexp
from sklearn.model_selection import train_test_split
from .shared_basis import SharedBasis
from .linear_algebra import chol, inv
from .regional import localcoords
from .span_solver import base_u
from .guarded_basis import conditional_order
from .multiclass_head import fit_newton_softmax


def pen(p,lam=.5):
    a=np.full(p,lam);a[0]=1e-6
    return a


def val_loss(Y,F):
    return logsumexp(F,axis=1)-np.sum(Y*F,axis=1)


def decision(base,new):
    gain=base-new;mu=float(gain.mean())
    guard=.5*float(gain.std(ddof=1))/np.sqrt(len(gain))+.001*float(base.mean())
    return mu>guard,mu,float(guard)


class LocalSpanBasis(SharedBasis):
    """Existing root recipes plus shared portable vspan functions."""
    def __init__(self,seed):
        super().__init__(seed)
        self.specs=[];self.coefficients=[];self.local_recipes=[]

    def transform(self,X):
        C=self.grammar.coords(X)
        A=self.grammar.matrix(C,self.grammar.active)
        if not self.specs:return A
        return np.column_stack([A,self.extra_matrix(localcoords(C))])

    def extra_matrix(self,C):
        # Share kernel matrices across all output directions.
        F=None
        for Z,c in zip(kernel_parts(C,self.specs),self.coefficients):
            Z=Z@c
            F=Z if F is None else F+Z
        return F

    def finalize(self,specs,coefficients):
        self.specs=specs;self.coefficients=coefficients
        self.local_recipes=[]
        for j in range(coefficients[0].shape[1]):
            # Drop unused zero-coefficient spans/centers from each exported
            # atom. In the individual arm this is exactly one center.
            ss=[];cs=[]
            for sp,c in zip(specs,coefficients):
                take=np.flatnonzero(c[:,j]!=0)
                if not len(take):continue
                tag,desc,centers,h,mu=sp
                ss.append((tag,desc,centers[take].copy(),h,mu[take].copy()))
                cs.append(np.ascontiguousarray(c[take,j]))
            bound=sum(float(np.sum(abs(c))) for c in cs)
            self.local_recipes.append(("vspan",tuple(ss),tuple(cs),bound))
        self.width_=len(self.grammar.active)+len(self.local_recipes)


def metric(C,Y,mode):
    U=C[1 if mode==0 else 2]
    n,d=U.shape;mu=U.mean(0);sd=np.maximum(U.std(0),.15);X=U-mu
    desc=[(("rank" if mode==0 else "raw",j),float(mu[j]),float(sd[j]*np.sqrt(d))) for j in range(d)]
    Z=X/sd
    B=inv(chol(Z.T@Z+.15*n*np.eye(d)),Z.T@Y)
    V,_,_=svd(B,full_matrices=False,check_finite=False)
    q=min(Y.shape[1]-1,8,d)
    W=V[:,:q]/sd[:,None];proj=X@W
    W*=.8/(np.maximum(proj.std(0),.15)[None,:]*np.sqrt(q))
    for w in W.T:
        m=float(mu@w)
        bound=max(1.25*float(np.sum(abs(w)))+1e-6,1e-6)
        kn=np.array([-bound,bound])
        rec=("proj",mode,w.copy(),kn,kn.copy(),m,1.)
        desc.append((("root_atom",rec),0.,1.))
    return tuple(desc)


def kernels(C,Y,r,h,seed,count=48):
    rng=np.random.default_rng(seed+21041);n=len(Y)
    specs=[];scales=[];parts=[]
    energy=np.sum(r*r,axis=1)/np.maximum(h,.02)
    energy=np.sqrt(np.minimum(energy,np.quantile(energy,.95))+np.mean(energy)*.1+1e-12)
    for mode in (0,1):
        desc=metric(C,Y,mode)
        T=np.column_stack([base_u(C,q) for q in desc])
        first=int(rng.choice(n,p=energy/energy.sum()))
        selected=[first];dist=np.sum((T-T[first])**2,axis=1)
        for _ in range(min(count,n)-1):
            v=dist*energy;v[selected]=0.
            j=int(np.argmax(v))
            if v[j]<1e-12:break
            selected.append(j);dist=np.minimum(dist,np.sum((T-T[j])**2,axis=1))
        centers=T[selected]
        D=np.maximum(np.sum(T*T,1)[:,None]+np.sum(centers*centers,1)-2*T@centers.T,0.)
        k0=max(1,min(n-1,max(12,int(n*.08))))
        kth=np.sqrt(np.maximum(np.partition(D,k0,axis=0)[k0],1e-8))
        # Quantize adaptive bandwidths into 3 equal-count groups so that
        # each shared span can evaluate many kernels in one matrix product.
        for factor in (.65,1.25):
            for ids in np.array_split(np.argsort(kth,kind="stable"),3):
                if not len(ids):continue
                bw=max(float(np.median(kth[ids]))*factor,1e-4)
                Z=np.exp(-.5*D[:,ids]/(bw*bw));m=Z.mean(0)
                sd=np.maximum(Z.std(0),.04)
                specs.append(("k",desc,centers[ids].copy(),bw,m.copy()))
                scales.append(sd);parts.append((Z-m)/sd)
    return specs,scales,np.column_stack(parts)


def compress(P,Z,r,h,pp,beta,penalty):
    # Profile the active feature space in a common-curvature surrogate.
    H=chol(P.T@(h[:,None]*P)+np.diag(pp))
    W=solve_triangular(H,P.T@(h[:,None]*Z),lower=True,check_finite=False)
    g=P.T@r-pp[:,None]*beta
    v=Z.T@r-W.T@solve_triangular(H,g,lower=True,check_finite=False)
    S=Z.T@(h[:,None]*Z)-W.T@W+penalty*np.eye(Z.shape[1])
    b=inv(chol(S),v)
    U,s,_=svd(b,full_matrices=False,check_finite=False)
    if not len(s) or s[0]<1e-12:return None
    rank=min(8,max(1,int(np.sum(s>.05*s[0]))),max(1,r.shape[1]-1))
    return U[:,:rank].copy(),s[:rank]


def kernel_parts(C,specs):
    """Cache the metric coordinates within one design evaluation."""
    views={}
    for _,desc,centers,h,mean in specs:
        key=id(desc)
        if key not in views:
            U=np.column_stack([base_u(C,q) for q in desc])
            views[key]=U,np.sum(U*U,axis=1)[:,None]
        U,norm=views[key]
        dist=np.maximum(norm+np.sum(centers*centers,1)-2*U@centers.T,0.)
        yield np.exp(-.5*dist/(h*h))-mean


def normalized_design(C,specs,scales):
    return np.column_stack([Z/sd[None,:] for Z,sd in zip(kernel_parts(C,specs),scales)])


def profile_geometry(A,beta,pp,Z):
    """One common curvature factor and cross matrix for all candidate spans."""
    f=A@beta;pr=softmax(f,axis=1)
    h=np.maximum(np.mean(pr*(1-pr),axis=1),.015)
    H=chol(A.T@(h[:,None]*A)+np.diag(pp))
    return f,inv(H,A.T@(h[:,None]*Z))


def conditional_fit(A,B,Y,beta,pp,Z,W,eta,f,P):
    """Exact objective restricted to beta_new=beta-P gamma."""
    T=Z-A@P;R=W-B@P
    M=P.T@(pp[:,None]*P)+eta*np.eye(Z.shape[1])
    a=P.T@(pp[:,None]*beta)
    L=chol(.125*(T.T@T)+M)
    D=np.ascontiguousarray(solve_triangular(L,T.T,lower=True,check_finite=False).T)
    U=solve_triangular(L,M,lower=True,check_finite=False)
    N=solve_triangular(L,U.T,lower=True,check_finite=False).T
    s=solve_triangular(L,a,lower=True,check_finite=False)
    shape=(Z.shape[1],Y.shape[1])
    def fun(x):
        v=x.reshape(shape);z=f+D@v;mv=N@v
        value=float(np.sum(val_loss(Y,z))+.5*np.sum(v*mv)-np.sum(s*v))
        grad=D.T@(softmax(z,axis=1)-Y)+mv-s
        return value,grad.ravel()
    result=minimize(fun,np.zeros(np.prod(shape)),jac=True,method="L-BFGS-B",options=dict(maxiter=300,gtol=1e-8,ftol=1e-12,maxls=30,maxcor=12))
    gamma=solve_triangular(L.T,result.x.reshape(shape),lower=False,check_finite=False)
    z=f+T@gamma;g=T.T@(softmax(z,axis=1)-Y)+M@gamma-a
    valid=bool(np.isfinite(gamma).all() and np.isfinite(result.fun) and np.max(abs(g))<.005)
    return B@beta+R@gamma,np.vstack([beta-P@gamma,gamma]),valid,int(result.nit)


def finish(basis,specs,scales,U):
    ss=[];cc=[];off=0
    for sp,sd in zip(specs,scales):
        m=len(sd);c=U[off:off+m]/sd[:,None];off+=m
        take=np.flatnonzero(np.any(c!=0,axis=1))
        if not len(take):continue
        tag,desc,centers,h,mu=sp
        ss.append((tag,desc,centers[take].copy(),h,mu[take].copy()))
        cc.append(np.ascontiguousarray(c[take]))
    basis.finalize(ss,cc)



def fit_adaptive_multiclass(X,Y,seed):
    n=len(X);labels=Y.argmax(1);k=Y.shape[1]
    if n<256 or k>32 or X.shape[1]>64 or np.bincount(labels,minlength=k).min()<4:
        return None,dict(multiclass_structure="not_applicable")
    a,b=train_test_split(np.arange(n),test_size=max(k,int(.22*n)),random_state=seed+2102,stratify=labels)
    if np.unique(labels[a]).size<k or np.unique(labels[b]).size<k:
        return None,dict(multiclass_structure="insufficient_inner_classes")
    # Bounded inner head for very large low-dimensional tables. Avoid
    # subsampling wide tables where we observed pilot overfit.
    if len(a)>3072+k and X.shape[1]<=24:
        a,_=train_test_split(a,train_size=3072,random_state=seed+2104,stratify=labels[a])
        if np.unique(labels[a]).size<k:
            return None,dict(multiclass_structure="insufficient_pilot_classes")
    basis=LocalSpanBasis(seed)
    A=basis.fit_transform(X[a],Y[a]);B=basis.transform(X[b]);g=basis.grammar
    C=localcoords(g.coords(X[a]));D=localcoords(g.coords(X[b]));p=A.shape[1]
    beta,diag=fit_newton_softmax(A,Y[a],pen(p))
    if not diag["converged"]:return None,dict(multiclass_structure="inner_not_converged")
    best=val_loss(Y[b],B@beta);lam=.5;accepted=False;history=[]
    f=B@beta
    opt=minimize_scalar(lambda t:float(np.mean(val_loss(Y[b],t*f))),bounds=(.4,2.5),method="bounded")
    cand=.1 if opt.x>1.15 else 2. if opt.x<.85 else None
    if cand is not None:
        z,dg=fit_newton_softmax(A,Y[a],pen(p,cand),beta)
        now=val_loss(Y[b],B@z);yes,mu,guard=decision(best,now)
        history.append(dict(kind="ridge",lam=cand,gain=mu,guard=guard,accepted=bool(yes and dg["converged"])))
        if yes and dg["converged"]:best=now;beta=z;lam=cand;accepted=True
    ix=np.sort(np.random.default_rng(seed+21042).choice(len(a),min(1024,len(a)),replace=False))
    V=tuple(z[ix] for z in C);P=A[ix];T=Y[a][ix];pr=softmax(P@beta,axis=1);r=T-pr
    h=np.maximum(np.mean(pr*(1-pr),axis=1),.015)
    specs,scales,Z=kernels(V,T,r,h,seed)
    eta=2.
    comp=compress(P,Z,r,h,pen(p,lam),beta,eta)
    grad=P.T@r-pen(p,lam)[:,None]*beta
    ids=conditional_order(P,Z*np.sqrt(.5/eta),r,h,pen(p,lam),grad,min(Z.shape[1],max(16,min(48,int(1.5*np.sqrt(n))))))
    directions=[]
    if comp is not None:directions.append(("compressed",comp[0]))
    if ids:directions.append(("individual",np.eye(Z.shape[1])[:,ids]))
    AA=normalized_design(C,specs,scales);BB=normalized_design(D,specs,scales)
    chosen=None
    f0,P0=profile_geometry(A,beta,pen(p,lam),AA)
    for kind,U in directions:
        f,z,valid,it=conditional_fit(A,B,Y[a],beta,pen(p,lam),AA@U,BB@U,eta,f0,P0@U)
        now=val_loss(Y[b],f);yes,mu,guard=decision(best,now)
        history.append(dict(kind=kind,gain=mu,guard=guard,added=U.shape[1],kernel_count=Z.shape[1],accepted=bool(yes and valid),iterations=it))
        if yes and valid and (chosen is None or now.mean()<chosen[0]):chosen=(float(now.mean()),U,z,kind)
    if chosen is not None:
        _,U,beta,kind=chosen
        finish(basis,specs,scales,U);accepted=True
    else:kind="none"
    if not accepted:
        return None,dict(multiclass_structure="rejected",history210=history,
                         inner_rows=len(a),validation_rows=len(b))
    full=basis.transform(X);pp=np.r_[pen(p,lam),np.full(full.shape[1]-p,eta)]
    beta,diag=fit_newton_softmax(full,Y,pp,beta)
    if not diag["converged"]:
        return None,dict(multiclass_structure="final_not_converged",history210=history)
    meta=dict(multiclass_structure="accepted",history210=history,lam210=lam,
              extra_penalty=eta,extra_shapes=full.shape[1]-p,selected_structure=kind,
              inner_rows=len(a),validation_rows=len(b))
    return (basis,beta,diag),meta
