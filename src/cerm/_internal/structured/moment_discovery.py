"""All-pool signed-bucket moments for conditional structure discovery.

The sketch approximates candidate curvature only. Cross-response
moments use all discovery-pool rows; final coefficients and heldout
loss remain exact for the selected dictionary.
"""
import numpy as np
from scipy.linalg import solve_triangular
from .linear_algebra import chol
from .fused_native import function, P, I, N
from .fast_initial_stats import matrix
from .growth import hats, lattice


def encode_candidates(recs,d):
    """Private bounded grammar for the candidate recipes of this engine."""
    rows=[];coeff=[];params=[]
    for r in recs:
        kind=r[0];off=len(coeff)
        if kind=="one":
            rows.append((6,0,0,0,off));params.append((0.,0.,1.))
        elif kind in ("raw","rank"):
            rows.append((7 if kind=="raw" else 8,r[1],0,0,off));params.append((0.,0.,1.))
        elif kind=="hinge":
            rows.append((0,r[1],0,0,off));params.append((r[2],0.,1.))
        elif kind=="quad":
            rows.append((1,r[1],r[2],0,off));params.append((0.,0.,1.))
        elif kind=="tensor":
            _,mode,i,j,k,c,mu,sd=r
            if mode not in (0,1) or not isinstance(k,(int,np.integer)) or np.shape(c)!=(k*k,) or not 2<=k<=17:return None
            rows.append((2+mode,i,j,k,off));params.append((0.,mu,sd));coeff.extend(c)
        elif kind=="proj":
            _,mode,w,kn,c,mu,sd=r
            if np.shape(w)!=(d,) or np.ndim(kn)!=1 or np.ndim(c)!=1:return None
            j=np.flatnonzero(w)
            if len(j)!=1 or w[j[0]]!=1. or mode not in (0,1) or len(c)!=len(kn):return None
            if not 2<=len(c)<=17 or kn[-1]<=kn[0] or not np.array_equal(kn,np.linspace(kn[0],kn[-1],len(kn))):return None
            rows.append((4+mode,int(j[0]),0,len(c),off))
            params.append((kn[0],kn[-1],mu));coeff.extend(c);coeff.append(sd)
        else:return None
    if any(not isinstance(v,(int,np.integer)) or not 0<=v<d for a in rows for v in a[1:3]):return None
    enc=np.asarray(rows,dtype=np.int32).reshape(-1,5)
    par=np.asarray(params,dtype=float).reshape(-1,3)
    c=np.asarray(coeff,dtype=float)
    if len(enc) and (np.any(enc[:,1:3]<0) or np.any(enc[:,1:3]>=d)):return None
    if not np.isfinite(par).all() or not np.isfinite(c).all():return None
    if any(r[0] in ("tensor","proj") and r[-1]<=0 for r in recs):return None
    return enc,par,c


class CompiledDictionary:
    """Optional mixed-recipe block renderer with one encoding per dictionary."""
    def __init__(self,recs,d,eval_rec):
        self.recs=recs;self.eval_rec=eval_rec;self.d=d
        self.enc=encode_candidates(recs,d)
        self.fn=function("mixed_matrix214",[P,P,P,P,I,P,P,N,N,N,P])

    def __call__(self,C):
        if self.fn is None or self.enc is None:
            return matrix(C,self.recs,self.eval_rec)
        a,par,c=self.enc
        R,Q,U,T=native_coords(C,self.d)
        if len(R)*max(len(a),self.d)>=2**31:
            return matrix(C,self.recs,self.eval_rec)
        out=np.empty((len(R),len(a)))
        self.fn(R,Q,U,T,a,par,c,len(R),R.shape[1],len(a),out)
        return out


def native_coords(C,d):
    V=tuple(np.ascontiguousarray(v,dtype=float) for v in C)
    if len(V)!=4 or V[0].ndim!=2 or V[0].shape[1]!=d or any(v.shape!=V[0].shape or not np.isfinite(v).all() for v in V):
        raise ValueError("invalid recipe coordinates")
    return V


def compiled_matrix(C,recs,eval_rec):
    return CompiledDictionary(recs,C[0].shape[1],eval_rec)(C)


def buckets(n,b,seed):
    if not 0<b<=n:raise ValueError("invalid sketch dimensions")
    if b==n:return np.arange(n,dtype=np.int32),np.ones(n)
    rng=np.random.default_rng(seed)
    ids=rng.integers(0,b,size=n,dtype=np.int32)
    sign=2.*rng.integers(0,2,size=n)-1.
    return ids,sign


def dense_sketch(A,ids,sign,b):
    fn=function("bucket_design214",[P,I,P,N,N,N,P])
    A=np.ascontiguousarray(A,dtype=float)
    if b<=0 or A.ndim!=2 or ids.shape!=(len(A),) or sign.shape!=(len(A),) or np.any(ids<0) or np.any(ids>=b) or b*A.shape[1]>=2**31 or A.size>=2**31:
        raise ValueError("invalid bucket design")
    out=np.zeros((b,A.shape[1]))
    if fn is None:
        np.add.at(out,ids,sign[:,None]*A)
    else:fn(A,ids,sign,len(A),A.shape[1],b,out)
    return out


def candidate_moments(C,recs,r,ids,sign,b,eval_rec):
    """Accumulate sketch, diagonal and response without an n-by-q matrix."""
    r=np.asarray(r,dtype=float)
    if r.ndim!=2 or not np.isfinite(r).all():raise ValueError("invalid candidate residuals")
    n=len(r);q=len(recs);k=r.shape[1]
    if b<=0 or not 0<k<=64 or len(C[0])!=n or ids.shape!=(n,) or sign.shape!=(n,) or np.any(ids<0) or np.any(ids>=b) or max(n*k,n*C[0].shape[1],b*q,q*k)>=2**31:
        raise ValueError("invalid candidate moment dimensions")
    Z=np.zeros((b,q));diag=np.zeros(q);h=np.zeros((q,k))
    enc=encode_candidates(recs,C[0].shape[1])
    fn=function("bucket_candidates214",[P,P,P,P,I,P,P,I,P,P,N,N,N,N,N,P,P,P])
    if fn is not None and enc is not None:
        a,par,c=enc
        R,Q,U,T=native_coords(C,C[0].shape[1])
        fn(R,Q,U,T,a,par,c,ids,sign,np.ascontiguousarray(r),n,R.shape[1],q,k,b,Z,diag,h)
    else:
        # Bounded column blocks, not the full candidate design.
        for lo in range(0,q,16):
            hi=min(q,lo+16)
            V=matrix(C,recs[lo:hi],eval_rec)
            Z[:,lo:hi]=dense_sketch(V,ids,sign,b)
            diag[lo:hi]=np.einsum("ij,ij->j",V,V)
            h[lo:hi]=V.T@r
    return Z,diag,h


class ShapeMoments:
    """Reuse sparse-support Gram/response and sketches across directions.

    A recipe whose normalized knot range exceeds the clipping bounds
    cannot safely use linear contraction. Evaluate that recipe with
    the original clipped evaluator in the direct moment kernel.
    """
    def __init__(self,r,seed,width=768):
        self.r=np.ascontiguousarray(r,dtype=float)
        self.n=len(r);self.b=min(self.n,width)
        if self.r.ndim!=2 or not 0<self.r.shape[1]<=64 or self.r.size>=2**31 or not np.isfinite(self.r).all():
            raise ValueError("invalid residual matrix")
        self.ids,self.sign=buckets(self.n,self.b,seed)
        self.cache={}

    def spline(self,t,u,k):
        t=np.ascontiguousarray(t,dtype=float)
        tensor=u is not None
        u=np.ascontiguousarray(u,dtype=float) if tensor else np.empty(0)
        if not isinstance(k,(int,np.integer)) or not 2<=k<=17 or t.shape!=(self.n,) or (tensor and u.shape!=t.shape) or not np.isfinite(t).all() or not np.isfinite(u).all():
            raise ValueError("invalid spline support inputs")
        p=k*k if tensor else k
        if self.b*p>=2**31:raise ValueError("spline sketch too large")
        G=np.zeros((p,p));H=np.zeros((p,self.r.shape[1]));S=np.zeros((self.b,p))
        fn=function("spline_bucket_moments214",[P,P,P,I,P,N,N,N,N,N,P,P,P])
        if fn is not None:
            fn(t,u,self.r,self.ids,self.sign,self.n,k,self.r.shape[1],int(tensor),self.b,G,H,S)
        else:
            for lo in range(0,self.n,512):
                hi=min(self.n,lo+512)
                B=lattice(t[lo:hi],u[lo:hi],k) if tensor else hats(t[lo:hi],k)
                G+=B.T@B;H+=B.T@self.r[lo:hi]
                S+=dense_sketch(B,self.ids[lo:hi],self.sign[lo:hi],self.b)
        return G,H,S

    def retain(self,rec,G,H,S,mass):
        c,mu,sd=rec[-3:]
        z=(c-mu)/sd
        # Convex combination of knots, so the whole spline is unclipped.
        if np.max(abs(z))>8.:return
        adjust=self.n/mass
        self.cache[id(rec)]=(rec,S@z,float(z@G@z)*adjust,(z@H)*adjust)

    def moments(self,C,recs,eval_rec):
        q=len(recs)
        S=np.empty((self.b,q));diag=np.empty(q);h=np.empty((q,self.r.shape[1]))
        missing=[]
        for j,rec in enumerate(recs):
            v=self.cache.get(id(rec))
            if v is None or v[0] is not rec:missing.append(j)
            else:S[:,j],diag[j],h[j]=v[1:]
        if missing:
            a,g,v=candidate_moments(C,[recs[j] for j in missing],self.r,self.ids,self.sign,self.b,eval_rec)
            S[:,missing]=a;diag[missing]=g;h[missing]=v
        return S,diag,h,q-len(missing)


def moment_order(A,C,recs,r,beta,pen,limit,eval_rec,shape,*,return_response=False,active_norm=None,active_response=None):
    """PSD sketched Schur surrogate with exact all-pool linear terms."""
    n=len(A);q=len(recs)
    if not q:
        result=([],dict(method="moment",sketch_rows=0,candidates=0))
        return (*result,np.empty((0,r.shape[1]))) if return_response else result
    b=shape.b
    scale=min(768,n)/n
    SA=dense_sketch(A,shape.ids,shape.sign,b)
    SZ,diag,h,reused=shape.moments(C,recs,eval_rec)
    anorm=np.einsum("ij,ij->j",A,A) if active_norm is None else active_norm
    def match(S,norm):
        ss=np.einsum("ij,ij->j",S,S)
        S*=np.sqrt(np.divide(np.maximum(norm,0.),ss,out=np.ones_like(norm),where=ss>1e-30))
        return int(np.sum((norm>1e-30)&(ss<=1e-30)))
    collisions=match(SA,anorm)+match(SZ,diag)
    SA*=np.sqrt(scale);SZ*=np.sqrt(scale)
    G=SA.T@SA;cross=SA.T@SZ
    grad=scale*(A.T@r if active_response is None else active_response)-pen[:,None]*beta
    if q<=256:
        selected=greedy_moments(G,cross,SZ.T@SZ,scale*h,grad,pen,limit)
    else:
        L=chol(G+np.diag(pen))
        W=solve_triangular(L,cross,lower=True,check_finite=False)
        rr=scale*h-W.T@solve_triangular(L,grad,lower=True,check_finite=False)
        den=np.maximum(np.einsum("ij,ij->j",SZ,SZ)+.5-np.einsum("ij,ij->j",W,W),.5)
        rows=np.empty((min(limit,q),q))
        available=np.ones(q,bool);selected=[]
        for it in range(min(limit,q)):
            score=np.sum(rr*rr,axis=1)/den
            score[~available]=-np.inf
            j=int(np.argmax(score))
            if not np.isfinite(score[j]) or score[j]<1e-10:break
            root=np.sqrt(den[j])
            c=SZ[:,j]@SZ-W[:,j]@W
            if it:c-=rows[:it,j]@rows[:it]
            c/=root;c[j]=root
            rows[it]=c
            rr-=c[:,None]*(rr[j]/root)[None,:]
            den=np.maximum(den-c*c,.5)
            available[j]=False;selected.append(j)
    result=(selected,dict(method="moment",sketch_rows=b,discovery_pool=n,candidates=q,
                          selected=len(selected),mass=float(scale*n),reused_shapes=reused,zero_sketch_columns=collisions))
    # This is the unsketched, unscaled (apart from target normalization)
    # response cross-product, not the conditional/sketched gradient.
    return (*result,h[selected]) if return_response else result

def greedy_moments(G,cross,Q,h,grad,pen,limit):
    """Exact Schur selection given arbitrary compatible moment blocks."""
    L=chol(G+np.diag(pen))
    W=solve_triangular(L,cross,lower=True,check_finite=False)
    H=Q-W.T@W;H=(H+H.T)*.5
    den=np.maximum(np.diag(H)+.5,.5).copy()
    rr=h-W.T@solve_triangular(L,grad,lower=True,check_finite=False)
    available=np.ones(len(den),bool);selected=[]
    for _ in range(min(limit,len(den))):
        score=np.sum(rr*rr,axis=1)/den
        score[~available]=-np.inf
        j=int(np.argmax(score))
        if not np.isfinite(score[j]) or score[j]<1e-10:break
        root=np.sqrt(den[j]);c=H[:,j]/root;c[j]=root
        rr-=c[:,None]*(rr[j]/root)[None,:]
        den=np.maximum(den-c*c,.5)
        H-=np.outer(c,c)
        available[j]=False;selected.append(j)
    return selected
