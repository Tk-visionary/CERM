"""Demand-driven block Gram and Cholesky growth.
Candidate recipes are evaluated on a bounded pilot, not on all rows.
Full-data trials compute only cross/new Gram blocks. Local CERM uses
the accepted dictionary after compilation.
"""
import math, time, numpy as np
from scipy.linalg import cholesky,cho_solve,solve_triangular,eigh
from .lazy import LazyGram

from .linear_algebra import sym

class GrowingGram:
    def __init__(self,A,y,lam,cap,intercept=True):
        n,k=A.shape
        self.A=np.empty((n,cap),order='F');self.A[:,:k]=A
        self.G=np.zeros((cap,cap));self.G[:k,:k]=A.T@A
        self.h=np.zeros(cap);self.h[:k]=A.T@y
        self.L=np.zeros((cap,cap));self.k=k;self.lam=lam;self.y=y
        pen=np.full(k,lam);
        if k and intercept:pen[0]=max(lam*1e-6,1e-9)
        self.L[:k,:k]=cholesky(sym(self.G[:k,:k])+np.diag(pen),lower=True,check_finite=False)
        self.beta=cho_solve((self.L[:k,:k],True),self.h[:k],check_finite=False)
        self.work=k*(k+1)//2
    def trial(self,Z):
        k=self.k;q=Z.shape[1]
        C=self.A[:,:k].T@Z;D=Z.T@Z;h=Z.T@self.y
        W=solve_triangular(self.L[:k,:k],C,lower=True,check_finite=False)
        S=sym(D-W.T@W)+self.lam*np.eye(q)
        U=cholesky(S,lower=True,check_finite=False)
        r=h-C.T@self.beta
        a=cho_solve((U,True),r,check_finite=False)
        P=solve_triangular(self.L[:k,:k].T,W,lower=False,check_finite=False)
        beta=np.r_[self.beta-P@a,a]
        self.work+=k*q+q*(q+1)//2
        return dict(Z=Z,C=C,D=D,h=h,W=W,U=U,beta=beta,P=P,a=a,gain=float(r@a))
    def accept(self,t):
        k=self.k;q=t['Z'].shape[1];j=k+q
        self.A[:,k:j]=t['Z'];self.G[:k,k:j]=t['C'];self.G[k:j,:k]=t['C'].T
        self.G[k:j,k:j]=t['D'];self.h[k:j]=t['h']
        self.L[k:j,:k]=t['W'].T;self.L[k:j,k:j]=t['U']
        self.beta=t['beta'];self.k=j
    def stats(self):
        k=self.k;return self.G[:k,:k].copy(),self.h[:k].copy(),float(self.y@self.y)

def hats(t,k):
    z=np.clip(t,0,1)*(k-1);i=np.minimum(z.astype(int),k-2);a=z-i
    H=np.zeros((len(t),k));rr=np.arange(len(t));H[rr,i]=1-a;H[rr,i+1]=a
    return H

def lattice(t,u,k):
    return (hats(t,k)[:,:,None]*hats(u,k)[:,None,:]).reshape(len(t),k*k)

class Recipes:
    def __init__(self,X):
        self.d=X.shape[1]
        q=np.quantile(X,np.r_[.01,.99,np.linspace(0,1,33)],axis=0)
        self.lo,self.hi=q[:2];self.scale=np.maximum(self.hi-self.lo,1e-12);q=q[2:]
        self.cdfs=[];self.rawknots=[]
        for j in range(self.d):
            x,idx,c=np.unique(q[:,j],return_index=True,return_counts=True)
            self.cdfs.append((x,(idx+(c-1)/2)/32))
            x,idx=np.unique(q[::4,j],return_index=True)
            self.rawknots.append((x,idx/8.))
        self.active=[];self.pairs=[];self.qstart=0
    def coords(self,X):
        R=np.column_stack([np.interp(X[:,j],x,p) for j,(x,p) in enumerate(self.cdfs)])
        U=np.column_stack([np.interp(X[:,j],x,p) for j,(x,p) in enumerate(self.rawknots)])
        Q=2*R-1;raw=2*np.clip((X-self.lo)/self.scale,-.5,1.5)-1
        return R,Q,raw,U
    def eval(self,coords,rec):
        R,Q,raw,U=coords
        kind=rec[0]
        if kind=='one':return np.ones(len(R))
        if kind=='raw':return raw[:,rec[1]]
        if kind=='rank':return Q[:,rec[1]]
        if kind=='hinge':return np.maximum(R[:,rec[1]]-rec[2],0.)
        if kind=='quad':return Q[:,rec[1]]*Q[:,rec[2]]
        if kind=='tensor':
            _,mode,i,j,k,c,mu,sd=rec;Z=(R,U)[mode]
            # Sparse lattice evaluation: only four nonzero coefficients.
            t=np.clip(Z[:,i],0,1)*(k-1);u=np.clip(Z[:,j],0,1)*(k-1)
            a=np.minimum(t.astype(int),k-2);b=np.minimum(u.astype(int),k-2);s=t-a;v=u-b
            f=(1-s)*(1-v)*c[a*k+b]+(1-s)*v*c[a*k+b+1]+s*(1-v)*c[(a+1)*k+b]+s*v*c[(a+1)*k+b+1]
            return np.clip((f-mu)/sd,-8,8)
        if kind=='proj':
            _,mode,w,kn,c,mu,sd=rec
            Z=(Q,raw)[mode];u=np.interp(Z@w,kn,np.linspace(0,1,len(kn)))
            t=u*(len(c)-1);i=np.minimum(t.astype(int),len(c)-2);a=t-i
            f=(1-a)*c[i]+a*c[i+1]
            return np.clip((f-mu)/sd,-8,8)
        raise ValueError(kind)
    def matrix(self,coords,rs):return np.column_stack([self.eval(coords,r) for r in rs])
    def transform(self,X):
        C=self.coords(X);return C[0],self.matrix(C,self.active)
    def bounds(self):
        return np.array([2. if r[0]=='raw' else 8. if r[0] in ('tensor','proj') else 1.-r[2] if r[0]=='hinge' else 1. for r in self.active])


def direct_ridge(A,y,lam):
    p=np.full(A.shape[1],lam);p[0]=max(1e-9,lam*1e-6)
    return cho_solve((cholesky(sym(A.T@A)+np.diag(p),lower=True,check_finite=False),True),A.T@y,check_finite=False)

def pool(g,C,y,base,rich=True):
    R,Q,raw,U=C;d=g.d
    # Separate residual for nonlinear proposal construction, fit on pilot only.
    A=g.matrix(C,base);r=y-A@direct_ridge(A,y,.1)
    groups=[]
    for j in range(d):
        groups.append([('hinge',j,k) for k in (.125,.25,.375,.625,.75,.875)])
    for i in range(d):
        for j in range(i,d):groups.append([('quad',i,j)])
    # Coarse interaction screening on rank and raw-coordinate bins.
    scores=[]
    for i in range(d):
        for j in range(i+1,d):
            v=np.minimum((R[:,i]*5).astype(int),4)*5+np.minimum((R[:,j]*5).astype(int),4)
            h=np.bincount(v,weights=r,minlength=25);n=np.bincount(v,minlength=25)
            scores.append((float(np.sum(h*h/(n+3.))),i,j))
    for _,i,j in sorted(scores,reverse=True)[:4]:
        for mode in (0,1):
            Z=(R,U)[mode];k=7
            B=lattice(Z[:,i],Z[:,j],k)
            # Compressed nonlinear interaction: fit one shape, add one scalar.
            c=cho_solve((cholesky(sym(B.T@B)+.75*np.eye(k*k),lower=True),True),B.T@r)
            f=B@c;sd=float(f.std())
            if sd>1e-6:groups.append([('tensor',mode,i,j,k,c,float(f.mean()),sd)])
    for mode,Z in enumerate((Q,raw)):
        cov=Z.T@Z/len(Z);ev,W=eigh(cov);W=(W/np.sqrt(np.maximum(ev,.03)))@W.T
        B=Z@W;ev,U0=eigh(sym(B.T@(B*r[:,None])))
        for j in np.argsort(-abs(ev))[:2]:
            w=W@U0[:,j];w=w/max(np.linalg.norm(w),1e-12)
            t=Z@w;kn=np.unique(np.quantile(t,np.linspace(0,1,17)))
            if len(kn)<3:continue
            u=np.interp(t,kn,np.linspace(0,1,len(kn)));H=hats(u,17)
            c=cho_solve((cholesky(sym(H.T@H)+.75*np.eye(17),lower=True),True),H.T@r)
            f=H@c;sd=float(f.std())
            if sd>1e-6:groups.append([('proj',mode,w,kn,c,float(f.mean()),sd)])
    return groups

def prepare(X,Y,a,b,seed,mode='fullgrow',pilot_cap=768,max_steps=12,return_coords=False):
    start=time.perf_counter()
    g=Recipes(X[a]);coords=g.coords(X)
    ca=tuple(z[a] for z in coords);cb=tuple(z[b] for z in coords)
    ya=Y[a];yb=Y[b]
    rng=np.random.default_rng(seed+1301)
    ix=np.sort(rng.choice(len(a),min(pilot_cap,len(a)),replace=False))
    pc=tuple(z[ix] for z in ca);py=ya[ix]
    base=[('one',)]+[('raw',j) for j in range(g.d)]+[('rank',j) for j in range(g.d)]+[('hinge',j,.5) for j in range(g.d)]
    groups=pool(g,pc,py,base)
    P=[g.matrix(pc,r) for r in groups]
    baseP=g.matrix(pc,base)
    Pnorm=[np.sum(z*z,axis=0) for z in P]
    baseA=g.matrix(ca,base);baseB=g.matrix(cb,base)
    cap=max(len(base),min(128,1+9*g.d))
    # Fixed lambda during growth, selected later by direct validation predictions.
    lam=.1
    G=GrowingGram(baseA,ya,lam,cap)
    B=np.empty((len(b),cap),order='F');B[:,:G.k]=baseB
    active=list(base);activeP=baseP;available=set(range(len(groups)))
    val=float(np.sum((yb-baseB@G.beta)**2));initial=val
    trials=0;rejected=0;accepted=[];materialized=G.k;screen_trials=0
    growth_start=time.perf_counter()
    pilot=GrowingGram(baseP,py,max(.003,lam*len(ix)/len(a)),cap)
    # Screen entire pilot pool using a single BLAS product, then compute
    # only shortlisted conditional blocks. Keep accepted pilot Gram.
    PP=np.ascontiguousarray(np.column_stack(P))
    bounds=np.r_[0,np.cumsum([z.shape[1] for z in P])]
    PN=np.concatenate(Pnorm)
    misses=0
    pending=[]
    if mode=="batch":
        # Select a bounded path of nested models entirely on pilot rows.
        # Full data activation is delayed until one of three checkpoints.
        # Extra pool recipes were fit on pilot labels, so this path is
        # a training heuristic, not an independent validation assessment.
        for step in range(max_steps):
            k=pilot.k
            if k>=cap:break
            residual=py-pilot.A[:,:k]@pilot.beta
            c=PP.T@residual
            v=c*c/(PN+.1)
            scores=[]
            for j in available:
                q=len(groups[j])
                if k+q<=cap:
                    scores.append((float(np.sum(v[bounds[j]:bounds[j+1]]))/math.sqrt(q),-j))
            if not scores:break
            best=None
            for _,nj in sorted(scores,reverse=True)[:6]:
                j=-nj;t=pilot.trial(P[j]);screen_trials+=1
                score=t['gain']/math.sqrt(len(groups[j]))
                if best is None or score>best[0]:best=(score,j,t)
            _,j,t=best
            # Bounded path, relative training improvement + noise-aware cost.
            gain=t['gain']
            if gain<.0006*max(float(py@py),1.):break
            pilot.accept(t);available.remove(j);pending.append(j)
        # Grow full Gram in batches of up to four selected groups.
        # Evaluate only prefixes, keep best held-out checkpoint.
        best_val=initial
        best_k=G.k
        best_active=list(base)
        for off in range(0,len(pending),4):
            js=pending[off:off+4];recs=[r for j in js for r in groups[j]]
            k=G.k
            Z=g.matrix(ca,recs);V=g.matrix(cb,recs);trials+=1;materialized+=len(recs)
            t=G.trial(Z);G.accept(t);B[:,k:G.k]=V;active.extend(recs)
            p=B[:,:G.k]@G.beta;vl=float(np.sum((yb-p)**2))
            accepted.append(dict(groups=js,kind="batch",width=len(recs),gain=t['gain'],val_sse=vl))
            if vl<best_val-max(1e-9,.0005*initial):
                best_val=vl;best_k=G.k;best_active=list(active)
        G.k=best_k;active=best_active;val=best_val
        G.beta=cho_solve((G.L[:G.k,:G.k],True),G.h[:G.k],check_finite=False)
    elif mode=="lazy":
        lazy=LazyGram(baseP,py,P,max(.003,lam*len(ix)/len(a)))
        for step in range(max_steps):
            k=G.k
            scores=lazy.scores(available,cap);screen_trials+=len(scores)
            if not scores:break
            gain,j=max(scores,key=lambda v:(v[0]/math.sqrt(len(groups[v[1]])),-v[1]))
            if gain<.0001*max(float(py@py),1.):break
            Z=g.matrix(ca,groups[j]);V=g.matrix(cb,groups[j]);materialized+=len(groups[j]);trials+=1
            t=G.trial(Z);q=len(groups[j])
            p=B[:,:k]@t['beta'][:k]+V@t['beta'][k:];vl=float(np.sum((yb-p)**2))
            available.remove(j)
            if t['gain']>1e-6*max(float(ya@ya),1.) and vl<val-max(1e-9,.0005*initial):
                G.accept(t);lazy.accept(j);B[:,k:k+q]=V;active.extend(groups[j])
                accepted.append(dict(group=int(j),kind=groups[j][0][0],width=q,gain=t['gain'],val_sse=vl));val=vl;misses=0
            else:
                rejected+=1;misses+=1
                if misses>=3:break
    else:
        for step in range(max_steps):
            k=G.k
            if k>=cap:break
            residual=py-activeP@G.beta
            c=PP.T@residual;v=c*c/(PN+.1)
            scores=[]
            for j in available:
                q=len(groups[j])
                if k+q<=cap:scores.append((float(np.sum(v[bounds[j]:bounds[j+1]]))/math.sqrt(q),-j))
            if not scores:break
            ranks=[]
            for _,nj in sorted(scores,reverse=True)[:4]:
                j=-nj;t=pilot.trial(P[j]);screen_trials+=1
                ranks.append((t['gain']/math.sqrt(len(groups[j])),-j,t))
            _,nj,pt=max(ranks,key=lambda v:(v[0],v[1]));j=-nj
            Z=g.matrix(ca,groups[j]);V=g.matrix(cb,groups[j]);materialized+=len(groups[j]);trials+=1
            t=G.trial(Z);q=len(groups[j])
            p=B[:,:k]@t['beta'][:k]+V@t['beta'][k:];vl=float(np.sum((yb-p)**2))
            available.remove(j)
            if t['gain']>1e-6*max(float(ya@ya),1.) and vl<val-max(1e-9,.0005*initial):
                G.accept(t);pilot.accept(pt);B[:,k:k+q]=V
                active.extend(groups[j]);activeP=pilot.A[:,:pilot.k]
                accepted.append(dict(group=int(j),kind=groups[j][0][0],width=q,gain=t['gain'],val_sse=vl));val=vl;misses=0
            else:
                rejected+=1;misses+=1
                if misses>=3:break
    # Reorder quadratics at the tail for local generator qstart convention.
    order=[i for i,r in enumerate(active) if r[0]!='quad']+[i for i,r in enumerate(active) if r[0]=='quad']
    g.active=[active[i] for i in order];g.pairs=[(r[1],r[2]) for r in g.active if r[0]=='quad']
    g.qstart=len(active)-len(g.pairs)
    H,h,c=G.stats();H=H[np.ix_(order,order)];h=h[order]
    tr0=(H,h,c);A=np.ascontiguousarray(G.A[:,:G.k][:,order]);BV=np.ascontiguousarray(B[:,:G.k][:,order])
    roots=[]
    for l in (.003,.03,.3,3.):
        pen=np.full(len(h),l);pen[0]=max(l*1e-6,1e-9)
        z=cho_solve((cholesky(sym(H)+np.diag(pen),lower=True,check_finite=False),True),h,check_finite=False)
        e=yb-BV@z;roots.append((float(e@e),l,z))
    _,lam,z=min(roots,key=lambda t:t[0])
    F=np.empty((len(X),len(h)));F[a]=A;F[b]=BV
    # H is reused as the full root normal matrix; no repeated A.T @ A here.
    diag=dict(pilot_rows=len(ix),base_width=len(base),pool_groups=len(groups),pool_width=len(base)+sum(len(r) for r in groups),
        full_trials=trials,screen_trials=screen_trials,rejected=rejected,materialized_width=materialized,active_width=len(h),
        gram_pairs=G.work,accepted=accepted,initial_val=initial,final_growth_val=val,growth_s=time.perf_counter()-growth_start,
        pool_s=growth_start-start,pilot_cross_pairs=lazy.work if mode=="lazy" else None)
    out=(g,coords[0],F,tr0,None,lam,z,diag)
    return (*out,coords) if return_coords else out
