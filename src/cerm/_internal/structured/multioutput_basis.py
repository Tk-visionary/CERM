"""Quadratic multi-output structure search with shared profiled moments.

Experimental; all output heads retain their original target scale and
ridge objective. Normalized residuals are used only for discovery.
"""
import time
import numpy as np
from scipy.linalg import solve_triangular, svd
from .growth import Recipes, lattice, hats
from .shared_basis import SharedBasis
from .fast_initial_stats import matrix
from .linear_algebra import chol, inv
from .guarded_basis import conditional_order, penalty
from .logarithmic_search import spline_stats, spline_normalization, native_pair_scores


class ProfileBasis(SharedBasis):
    """Batched reference dictionary compiler, with coordinate reuse.

    Tied scores can reorder under different summation orders.
    """

    def compile(self,X,Y,*,reuse_moments=False,reuse_response=False):
        g=self.grammar=Recipes(X);C=g.coords(X);d=X.shape[1]
        base=[("one",)]+[(t,j) for t in ("raw","rank") for j in range(d)]+[("hinge",j,.5) for j in range(d)]
        A=matrix(C,base,g.eval)
        sd=Y.std(axis=0);mu=Y.mean(0);scale=np.where(sd>1e-12,sd,1.)
        T=(Y-mu)/scale
        G0=A.T@A
        L=chol(G0+np.diag(penalty(A.shape[1])))
        if reuse_response:
            H0=A.T@Y
            # Intercept is the first base column. The standardized
            # target cross-moment is an affine transform of raw H0.
            HT=(H0-G0[:,0,None]*mu)/scale
            # Subtracting a large location can amplify roundoff. Keep
            # the centered direct product when the target is ill-scaled.
            unsafe=abs(mu)>1e4*scale
            if np.any(unsafe):HT[:,unsafe]=A.T@T[:,unsafe]
        else:
            HT=A.T@T
        r=T-A@inv(L,HT)
        ix=np.sort(np.random.default_rng(self.random_state).choice(len(X),min(1024,len(X)),replace=False))
        V=tuple(z[ix] for z in C);rv=r[ix]
        pool=[("hinge",j,k) for j in range(d) for k in (.125,.25,.375,.625,.75,.875)]
        pool += [("quad",i,j) for i in range(d) for j in range(i,d)]
        scores=np.empty(len(pool))
        for lo in range(0,len(pool),128):
            Z=matrix(V,pool[lo:lo+128],g.eval);Z-=Z.mean(0)
            v=Z.T@rv
            scores[lo:lo+len(v)]=np.sum(v*v,axis=1)/(np.einsum("ij,ij->j",Z,Z)+.5)
        order=np.argsort(-scores,kind="stable")
        added=[pool[j] for j in order[:self.extra] if scores[j]>1e-12]
        g.active=base+added;self.width_=len(g.active)
        Z=matrix(C,added,g.eval)
        if reuse_moments:
            cross=A.T@Z
            G=np.block([[G0,cross],[cross.T,Z.T@Z]])
            H=np.vstack([H0 if reuse_response else A.T@Y,Z.T@Y])
            return np.column_stack([A,Z]),C,G,H
        return np.column_stack([A,Z]),C

    def fit_transform(self,X,target,sample_weight=None):
        if sample_weight is not None:
            return super().fit_transform(X,target,sample_weight)
        return self.compile(X,target)[0]

    def transform(self,X):
        g=self.grammar
        return matrix(g.coords(X),g.active,g.eval)


def moments(A,Y):
    G=A.T@A;H=A.T@Y
    L=chol(G+np.diag(penalty(A.shape[1])))
    return G,H,L,inv(L,H)


def pair_scores(C,r,*,native=False):
    """Shared bin indices; no per-row/per-pair dense outer tensor."""
    R=C[0];n,d=R.shape
    if native:
        result=native_pair_scores(R,r)
        if result is not None:return result
    ii,jj=np.triu_indices(d,1)
    bins=np.minimum((R*5).astype(int),4)
    out=[]
    # Limit intermediate IDs to 32 pairs times pilot rows.
    for lo in range(0,len(ii),32):
        i,j=ii[lo:lo+32],jj[lo:lo+32];m=len(i)
        ids=(5*bins[:,i]+bins[:,j]+25*np.arange(m)[None,:]).ravel()
        count=np.bincount(ids,minlength=25*m).reshape(m,25)+.5
        score=np.zeros(m)
        for v in r.T:
            h=np.bincount(ids,weights=np.repeat(v,m),minlength=25*m).reshape(m,25)
            score+=np.sum(h*h/count,axis=1)
        out.extend((float(a),int(b),int(c)) for a,b,c in zip(score,i,j))
    return sorted(out,reverse=True)


def tensor_candidates(C,r,pairs,resolutions=(5,),rank=2,*,sparse=False,mass=None,shape=None):
    out=[]
    for _,i,j in pairs:
        for mode,U in enumerate((C[0],C[3])):
            for k in resolutions:
                if shape is not None:
                    G,H,S=shape.spline(U[:,i],U[:,j],k)
                elif sparse:
                    G,H=spline_stats(U[:,i],U[:,j],r,k)
                else:
                    B=lattice(U[:,i],U[:,j],k);G,H=B.T@B,B.T@r
                if mass is not None:
                    G*=mass/len(r);H*=mass/len(r)
                z=inv(chol(G+.75*np.eye(k*k)),H)
                u,s,_=svd(z,full_matrices=False,check_finite=False)
                for c,v in zip(u[:,:rank].T,s[:rank]):
                    if v<1e-10:continue
                    if sparse:
                        mu,sd=spline_normalization(G,c,len(r) if mass is None else mass)
                    else:
                        f=B@c;mu=float(f.mean());sd=float(f.std())
                    if sd>1e-7:
                        rec=("tensor",mode,i,j,k,c.copy(),mu,sd)
                        out.append(rec)
                        if shape is not None:shape.retain(rec,G,H,S,len(r) if mass is None else mass)
    return out


def univariate_candidates(C,r,*,sparse=False,mass=None,shape=None):
    """Learn residual spline directions shared across outputs."""
    d=C[0].shape[1];out=[]
    for mode,U in enumerate((C[1],C[2])):
        for j in range(d):
            x=U[:,j];lo=float(x.min());hi=float(x.max())
            if hi-lo<1e-8:continue
            k=17;kn=np.linspace(lo,hi,k);t=(x-lo)/(hi-lo)
            D=np.diff(np.eye(k),n=2,axis=0)
            if shape is not None:
                G,H,S=shape.spline(t,None,k)
            elif sparse:
                G,H=spline_stats(t,None,r,k)
            else:
                B=hats(t,k);G,H=B.T@B,B.T@r
            if mass is not None:
                G*=mass/len(r);H*=mass/len(r)
            z=inv(chol(G+.5*np.eye(k)+.25*D.T@D),H)
            u,s,_=svd(z,full_matrices=False,check_finite=False)
            w=np.zeros(d);w[j]=1.
            for c,v in zip(u[:,:2].T,s[:2]):
                if v<1e-10:continue
                if sparse:
                    mu,sd=spline_normalization(G,c,len(r) if mass is None else mass)
                else:
                    f=B@c;mu=float(f.mean());sd=float(f.std())
                if sd>1e-7:
                    rec=("proj",mode,w.copy(),kn.copy(),c.copy(),mu,sd)
                    out.append(rec)
                    if shape is not None:shape.retain(rec,G,H,S,len(r) if mass is None else mass)
    return out


class ProfileMoments:
    """Share inner block moments across nested fits and the final refit."""

    def __init__(self,A,B,Y,Z,W,L,beta,eta=.5,*,residual_rhs=None):
        self.cross=A.T@Z
        self.gram=Z.T@Z
        # The selected-column residual moments were already accumulated
        # before sketch curvature selection. Recover original-scale RHS
        # by Z^T Y = Z^T (Y-A beta) + (A^T Z)^T beta.
        if residual_rhs is None:
            self.rhs=Z.T@Y
            residual_rhs=self.rhs-self.cross.T@beta
        else:
            self.rhs=residual_rhs+self.cross.T@beta
        V=solve_triangular(L,self.cross,lower=True,check_finite=False)
        self.V=V
        self.P=solve_triangular(L.T,V,lower=False,check_finite=False)
        self.S=chol(self.gram-V.T@V+eta*np.eye(Z.shape[1]))
        self.residual_rhs=residual_rhs
        self.D=W-B@self.P
        self.beta=beta
        self.f=B@beta

    def factor(self,L,q):
        return np.block([[L,np.zeros((len(L),q))],[self.V[:,:q].T,self.S[:q,:q]]])

    def predict(self,q):
        gamma=inv(self.S[:q,:q],self.residual_rhs[:q])
        return self.f+self.D[:,:q]@gamma

    def coefficients(self,q):
        gamma=inv(self.S[:q,:q],self.residual_rhs[:q])
        return np.vstack([self.beta-self.P[:,:q]@gamma,gamma])

    def full_moments(self,G,H,B,W,Y,q):
        # Only validation rows and already available inner statistics.
        J=np.column_stack([B,W[:,:q]])
        cross=self.cross[:,:q]
        GG=np.block([[G,cross],[cross.T,self.gram[:q,:q]]])+J.T@J
        HH=np.vstack([H,self.rhs[:q]])+J.T@Y
        return GG,HH


def schur_order(A,Z,r,pen,grad,limit,weight=None):
    """Use a bounded dense Schur block when affordable; otherwise lazy rows."""
    if weight is not None:
        w=np.sqrt(weight)[:,None]
        A=A*w;Z=Z*w;r=r*w
    if Z.shape[1]>256:
        return conditional_order(A,Z,r,np.ones(len(A)),pen,grad,limit)
    L=chol(A.T@A+np.diag(pen))
    W=solve_triangular(L,A.T@Z,lower=True,check_finite=False)
    H=Z.T@Z-W.T@W
    H=(H+H.T)*.5
    den=np.maximum(np.diag(H)+.5,.5).copy()
    rr=Z.T@r-W.T@solve_triangular(L,grad,lower=True,check_finite=False)
    available=np.ones(len(den),bool);selected=[]
    for _ in range(limit):
        score=np.sum(rr*rr,axis=1)/den
        score[~available]=-np.inf
        j=int(np.argmax(score))
        if not np.isfinite(score[j]) or score[j]<1e-10:break
        root=np.sqrt(den[j]);c=H[:,j]/root
        c[j]=root
        rr-=c[:,None]*(rr[j]/root)[None,:]
        den=np.maximum(den-c*c,.5)
        H-=np.outer(c,c)
        available[j]=False;selected.append(j)
    return selected


def accept(base,new):
    gain=base-new;mean=float(gain.mean())
    guard=.5*float(gain.std(ddof=1)/np.sqrt(len(gain)))+.001*float(base.mean())
    return mean>guard,mean,guard


def shared_pair_screen(C,r,seed):
    if C[0].shape[1]<=24 and r.shape[1]<=32:
        return pair_scores(C,r,native=True)
    ix=np.sort(np.random.default_rng(seed).choice(len(r),min(768,len(r)),replace=False))
    first=pair_scores(tuple(z[ix] for z in C),r[ix],native=True)
    b=np.minimum((C[0]*5).astype(int),4)
    result=[]
    for _,i,j in first[:24]:
        ids=5*b[:,i]+b[:,j]
        mass=np.bincount(ids,minlength=25)+.5
        z=np.stack([np.bincount(ids,weights=v,minlength=25) for v in r.T],axis=1)
        result.append((float(np.sum(z*z/mass[:,None])),i,j))
    return sorted(result,reverse=True)


def fit_multioutput_profile(X,Y,seed,mode,*,selection_only=False,discovery=None,ledger=False,space=None):
    n,d=X.shape;k=Y.shape[1]
    if n<256 or n>100000 or d>64 or k>64 or n*(3*d+97)>20000000:
        return None,dict(multioutput_structure="not_applicable")
    t=time.process_time()
    sparse=mode in ("fast","log")
    order=np.random.default_rng(seed+2092).permutation(n)
    cut=int(.8*n);a,b=order[:cut],order[cut:]
    Ya,Yb=Y[a],Y[b]
    basis=ProfileBasis(seed)
    if sparse:
        A,C,G,H=basis.compile(X[a],Ya,reuse_moments=True,reuse_response=ledger)
        L=chol(G+np.diag(penalty(len(G))));beta=inv(L,H)
    else:
        A,C=basis.compile(X[a],Ya);G,H,L,beta=moments(A,Ya)
    g=basis.grammar;D=g.coords(X[b]);B=matrix(D,g.active,g.eval);p=A.shape[1]
    base=.5*np.sum((Yb-B@beta)**2,axis=1)
    if space in ("lean","balanced"):
        from .unified_spaces218 import grow_unified
        selected,diag=grow_unified(basis,A,B,C,D,Ya,Yb,G,H,L,beta,seed,
                                   selection_only=selection_only,mode=space,started_at=t)
        if selected is not None or selection_only:return selected,diag
        A,C,G,H=basis.compile(X,Y,reuse_moments=True,reuse_response=True)
        z=inv(chol(G+np.diag(penalty(len(G)))),H)
        gm=float(np.max(abs(G@z-H+penalty(len(G))[:,None]*z)))
        if not np.isfinite(z).all() or not np.isfinite(gm) or gm>1e-7+1e-9*np.max(abs(H)):
            return None,dict(multioutput_structure="numerical_fallback")
        diag.update(solver="unified_space_quadratic",converged=True,gradient_inf=gm)
        return (basis,np.ascontiguousarray(z),diag),diag
    sd=Ya.std(axis=0);scale=np.where(sd>1e-12,sd,1.)
    # Large location/scale ratios can make reconstructed cross-moments
    # cancellation-sensitive. Keep the original direct response products
    # in that case, while still carrying the exact dictionary ledger.
    reuse_response=ledger and bool(np.all(abs(Ya.mean(0))<=1e4*scale))
    history_pilot=[]
    moment=discovery=="moment"
    if ledger:
        from .moment_ledger import MomentLedger
    if moment:
        from .moment_discovery import moment_order, ShapeMoments
    design=matrix
    if discovery in ("moment","compiled"):
        from .moment_discovery import compiled_matrix
        design=compiled_matrix
    if discovery is not None:
        from .informative_pilot import discovery_sample
        rr=(Ya-A@beta)/scale
        pairs=shared_pair_screen(C,rr,seed+2091)
        if moment:
            V=C;P=A;r=rr;w=None
        else:
            ix,w,info=discovery_sample(A,C,rr,L,pairs,seed+2091,"shared" if discovery=="compiled" else discovery)
            history_pilot.append(info)
            V=tuple(z[ix] for z in C);P=A[ix];r=rr[ix]
    else:
        ix=np.sort(np.random.default_rng(seed+2091).choice(len(a),min(768,len(a)),replace=False))
        V=tuple(z[ix] for z in C);P=A[ix]
        r=(Ya[ix]-P@beta)/scale;w=None
    if not moment:
        grad=P.T@(r if w is None else w[:,None]*r)-penalty(p)[:,None]*(beta/scale)
    active=set(g.active)
    primitive=[("hinge",j,x) for j in range(d) for x in (.125,.25,.375,.625,.875)]
    primitive += [("quad",i,j) for i in range(d) for j in range(i,d)]
    primitive=[z for z in primitive if z not in active]
    shape=ShapeMoments(rr,seed+2091) if moment else None
    if discovery is not None:
        pool=primitive+tensor_candidates(C,rr,pairs[:8],sparse=True,mass=min(768,len(rr)),shape=shape)
    else:
        pairs=pair_scores(V,r,native=sparse)
        pool=primitive+tensor_candidates(V,r,pairs[:8],sparse=sparse)
    history=[];chosen=None
    def evaluate(pool,limit,counts,name):
        if not pool:return
        nonlocal chosen
        residual_rhs=None
        if moment:
            reuse=dict(active_norm=np.diag(G),active_response=(H-G@beta)/scale) if reuse_response else {}
            result=moment_order(A,C,pool,rr,beta/scale,penalty(p),limit,g.eval,shape,return_response=reuse_response,**reuse)
            ids,info=result[:2]
            if ledger:
                info["reused_response_columns"]=len(ids) if reuse_response else 0
            if reuse_response:
                residual_rhs=result[2]*scale
            history_pilot.append(info)
        else:
            Z=matrix(V,pool,g.eval)
            ids=schur_order(P,Z,r,penalty(p),grad,min(limit,len(pool)),w)
        recs=[pool[j] for j in ids]
        if not recs:return
        AA=design(C,recs,g.eval);BB=design(D,recs,g.eval)
        counts=sorted(set(min(q,len(recs)) for q in counts))
        stats=ProfileMoments(A,B,Ya,AA,BB,L,beta,residual_rhs=residual_rhs)
        for q in counts:
            f=stats.predict(q)
            now=.5*np.sum((Yb-f)**2,axis=1);yes,mu,guard=accept(base,now)
            history.append(dict(kind=name,added=q,gain=mu,guard=guard,accepted=bool(yes)))
            if yes and (chosen is None or now.mean()<chosen[0]):
                chosen=(float(now.mean()),recs[:q],BB,name,stats,q,AA)
    evaluate(pool,32,[32],"reference")
    if mode in ("adaptive","fast","log") and chosen is not None:
        _,recs,BB,_,stats,q,AA=chosen
        # Work on the remaining signal after the accepted exact quadratic fit.
        # Stage209 prefix stays fixed; only a new small block is searched.
        J=np.column_stack([A,AA[:,:q]])
        K=np.column_stack([B,BB[:,:q]])
        c=stats.coefficients(q)
        # The exact accepted block already has these cross and response
        # moments. Keep them for the next screen and final ledger.
        G0=np.block([[G,stats.cross[:,:q]],[stats.cross[:,:q].T,stats.gram[:q,:q]]])
        H0=np.vstack([H,stats.rhs[:q]])
        if discovery is not None:
            residual0=(Ya-J@c)/scale
            ppairs=shared_pair_screen(C,residual0,seed+2093)
            if moment:
                V=C;F=J;residual=residual0;w=None
            else:
                ix,w,info=discovery_sample(J,C,residual0,stats.factor(L,q),ppairs,seed+2093,"shared" if discovery=="compiled" else discovery)
                history_pilot.append(info)
                V=tuple(z[ix] for z in C);F=J[ix];residual=residual0[ix]
            mass=min(768,len(residual0))
            shape=ShapeMoments(residual0,seed+2093) if moment else None
            extra=univariate_candidates(C,residual0,sparse=True,mass=mass,shape=shape)
            extra+=tensor_candidates(C,residual0,ppairs[:4],(9,),rank=2,sparse=True,mass=mass,shape=shape)
        else:
            F=J[ix]
            residual=(Ya[ix]-F@c)/scale
            extra=univariate_candidates(V,residual,sparse=sparse)
            ppairs=pair_scores(V,residual,native=sparse)
            extra+=tensor_candidates(V,residual,ppairs[:4],(9,),rank=2,sparse=sparse)
        if not moment:
            gradient=F.T@(residual if w is None else w[:,None]*residual)-penalty(F.shape[1])[:,None]*(c/scale)
        if extra:
            residual_rhs=None
            if moment:
                reuse=dict(active_norm=np.diag(G0),active_response=(H0-G0@c)/scale) if reuse_response else {}
                result=moment_order(J,C,extra,residual0,c/scale,penalty(J.shape[1]),32,g.eval,shape,return_response=reuse_response,**reuse)
                ids,info=result[:2]
                if ledger:
                    info["reused_response_columns"]=len(ids) if reuse_response else 0
                if reuse_response:
                    residual_rhs=result[2]*scale
                history_pilot.append(info)
            else:
                Z=matrix(V,extra,g.eval)
                ids=schur_order(F,Z,residual,penalty(F.shape[1]),gradient,min(32,len(extra)),w)
            selected=[extra[j] for j in ids]
            if selected:
                U=design(C,selected,g.eval);W=design(D,selected,g.eval)
                # Reuse the original inner blocks and append only cross/new
                # moments. No factorization for each candidate resolution.
                L0=stats.factor(L,q) if sparse else chol(G0+np.diag(penalty(len(G0))))
                ref=.5*np.sum((Yb-K@c)**2,axis=1)
                update=ProfileMoments(J,K,Ya,U,W,L0,c,residual_rhs=residual_rhs)
                best=None
                for size in sorted(set(min(v,len(selected)) for v in (4,8,16,32))):
                    pred=update.predict(size)
                    now=.5*np.sum((Yb-pred)**2,axis=1)
                    yes,mu,guard=accept(ref,now)
                    history.append(dict(kind="residual_resolution",added=q+size,gain=mu,guard=guard,accepted=bool(yes)))
                    if yes and (best is None or now.mean()<best[0]):
                        best=(float(now.mean()),size)
                if best is not None:
                    _,size=best
                    g.active+=recs+selected[:size];basis.width_=len(g.active)
                    if space in ("multi","compact"):
                        from .shared_spaces217 import grow_spaces
                        # Preserve the strong learned parent directions.
                        cross=update.cross[:,:size]
                        GG=np.block([[G0,cross],[cross.T,update.gram[:size,:size]]])
                        HH=np.vstack([H0,update.rhs[:size]])
                        return grow_spaces(basis,np.column_stack([J,U[:,:size]]),
                                           np.column_stack([K,W[:,:size]]),C,D,Ya,Yb,
                                           GG,HH,update.factor(L0,size),update.coefficients(size),seed,
                                           selection_only=selection_only,history=history,
                                           initial_added=q+size,rounds=1 if space=="compact" else 2,budget=32 if space=="compact" else 64,started_at=t)
                    if selection_only:
                        diag=dict(multioutput_structure="accepted",history211=history,
                                  inner_rows=len(a),validation_rows=len(b),
                                  selected_structure="residual_resolution",extra_shapes=q+size)
                        if discovery is not None:diag["discovery213"]=history_pilot
                        M=None
                        if ledger:
                            GG,HH=update.full_moments(G0,H0,K,W,Yb,size)
                            M=MomentLedger(GG,HH,n)
                        return (basis,M,diag),diag
                    G,H=update.full_moments(G0,H0,K,W,Yb,size)
                    beta=inv(chol(G+np.diag(penalty(len(G)))),H)
                    beta=np.ascontiguousarray(beta)
                    gm=float(np.max(abs(G@beta-H+penalty(len(beta))[:,None]*beta)))
                    if np.isfinite(beta).all() and np.isfinite(gm) and gm<=1e-7+1e-9*np.max(abs(H)):
                        diag=dict(multioutput_structure="accepted",history211=history,
                                  inner_rows=len(a),validation_rows=len(b),
                                  selected_structure="residual_resolution",extra_shapes=q+size,
                                  compile_cpu=time.process_time()-t,solver="shared_profile_quadratic",
                                  converged=True,gradient_inf=gm)
                        if discovery is not None:diag["discovery213"]=history_pilot
                        return (basis,beta,diag),diag
                    return None,dict(multioutput_structure="numerical_fallback")
    diagnostics=dict(multioutput_structure="rejected",history211=history,
                     inner_rows=len(a),validation_rows=len(b))
    if discovery is not None:diagnostics["discovery213"]=history_pilot
    if chosen is None:
        if selection_only:
            return None,diagnostics
        # Stage209 fallback is the full-training reference dictionary.
        if sparse:
            A,C,G,H=basis.compile(X,Y,reuse_moments=True,reuse_response=ledger)
            L=chol(G+np.diag(penalty(len(G))));beta=inv(L,H)
        else:
            A=basis.fit_transform(X,Y);G,H,L,beta=moments(A,Y)
        diagnostics.update(compile_cpu=time.process_time()-t)
    else:
        _,extra,BB,name,stats,q,_=chosen
        g.active+=extra;basis.width_=len(g.active)
        if space in ("multi","compact"):
            from .shared_spaces217 import grow_spaces
            AA=chosen[6]
            cross=stats.cross[:,:q]
            GG=np.block([[G,cross],[cross.T,stats.gram[:q,:q]]])
            HH=np.vstack([H,stats.rhs[:q]])
            return grow_spaces(basis,np.column_stack([A,AA[:,:q]]),np.column_stack([B,BB[:,:q]]),
                               C,D,Ya,Yb,GG,HH,stats.factor(L,q),stats.coefficients(q),seed,
                               selection_only=selection_only,history=history,
                               initial_added=q,rounds=1 if space=="compact" else 2,budget=32 if space=="compact" else 64,started_at=t)
        if selection_only:
            diagnostics.update(multioutput_structure="accepted",selected_structure=name,extra_shapes=len(extra))
            M=None
            if ledger:
                GG,HH=stats.full_moments(G,H,B,BB,Yb,q)
                M=MomentLedger(GG,HH,n)
            return (basis,M,diagnostics),diagnostics
        # Reuse exact inner base/cross/new Gram and response moments.
        GG,HH=stats.full_moments(G,H,B,BB,Yb,q)
        L=chol(GG+np.diag(penalty(len(GG))))
        beta=inv(L,HH)
        G,H=GG,HH
        diagnostics.update(multioutput_structure="accepted",selected_structure=name,
                           extra_shapes=len(extra),compile_cpu=time.process_time()-t)
    beta=np.ascontiguousarray(beta)
    gm=float(np.max(np.abs(G@beta-H+penalty(len(beta))[:,None]*beta)))
    if not np.isfinite(beta).all() or not np.isfinite(gm) or gm>1e-7+1e-9*np.max(abs(H)):
        return None,dict(multioutput_structure="numerical_fallback")
    diagnostics.update(solver="shared_profile_quadratic",converged=True,gradient_inf=gm)
    return (basis,beta,diagnostics),diagnostics


def fit_logarithmic_multioutput(X,Y,seed,mode,*,discovery=None,ledger=False,matrixfree=None,space=None):
    from .logarithmic_search import pilot_rows, uniform_pilot, final_moments
    n,d=X.shape;k=Y.shape[1]
    if n<256 or d>64 or k>64:
        return None,dict(multioutput_structure="not_applicable")
    t=time.process_time()
    m=pilot_rows(n)
    if m==n:
        selected,diag=fit_multioutput_profile(X,Y,seed,"fast",discovery=discovery,ledger=ledger,space=space)
        diag.update(search_rows=n,search_fraction=1.,logarithmic_pilot=False)
        if ledger and selected is not None:
            diag.update(reused_fit_rows=0,refit_rows=0,exact_moment_ledger=False)
        if matrixfree is not None and selected is not None:
            diag["matrixfree216"]="full_row"
        return selected,diag
    ix=uniform_pilot(n,m,seed+2121)
    Xp,Yp=X[ix],Y[ix]
    if m>100000 or m*(3*d+97)>20000000:
        return None,dict(multioutput_structure="not_applicable")
    selected,diag=fit_multioutput_profile(Xp,Yp,seed,mode,selection_only=True,discovery=discovery,ledger=ledger,space=space)
    M=None
    if selected is None:
        # Even a rejection keeps structure work within the same sampled
        # budget. Compile the reference dictionary on the entire pilot,
        # then solve its original ridge objective on ALL training rows.
        # Unlike the exact path this can change the fallback dictionary.
        basis=ProfileBasis(seed)
        if ledger:
            from .moment_ledger import MomentLedger
            _,_,G,H=basis.compile(Xp,Yp,reuse_moments=True,reuse_response=True)
            M=MomentLedger(G,H,m)
        else:
            basis.fit_transform(Xp,Yp)
        diag["sampled_reference_fallback"]=True
    else:
        basis,M,_=selected
    search_cpu=time.process_time()-t
    renderer=None
    if discovery in ("moment","compiled"):
        from .moment_discovery import CompiledDictionary
        renderer=CompiledDictionary(basis.grammar.active,d,basis.grammar.eval)
    solved=None
    if space in ("multi","compact","lean","balanced") and M is not None and diag.get("space_nodes",0)>=8:
        from .local_refit217 import local_complement
        solved,info=local_complement(basis,X,Y,ix,M,diag["space_nodes"])
        diag.update(info)
    if solved is None and matrixfree in ("overlap","auto") and M is not None:
        from .matrixfree216 import solve_overlap
        solved,info=solve_overlap(basis,X,Y,ix,M,adaptive=matrixfree=="auto")
        diag.update(info)
    if solved is None:
        raw_renderer=None
        if matrixfree in ("auto","fused"):
            from .nested_render216 import NestedRenderer
            raw_renderer=NestedRenderer(basis.grammar)
            diag["nested_renderer216"]=raw_renderer.fn is not None
        beta,gm,scale=final_moments(basis,X,Y,renderer=renderer,ledger=M,
                                   pilot_indices=ix if M is not None else None,raw_renderer=raw_renderer)
    else:
        beta,gm,scale=solved
    if ledger:
        diag.update(reused_fit_rows=m if M is not None else 0,
                    refit_rows=n-m if M is not None else n,
                    exact_moment_ledger=M is not None)
    if not np.isfinite(beta).all() or not np.isfinite(gm) or gm>1e-7+1e-9*scale:
        return None,dict(multioutput_structure="numerical_fallback")
    diag.update(search_rows=m,search_fraction=m/n,logarithmic_pilot=True,selection_cpu=search_cpu,
                compile_cpu=time.process_time()-t,solver="shared_logarithmic_profile",
                converged=True,gradient_inf=gm)
    return (basis,beta,diag),diag
