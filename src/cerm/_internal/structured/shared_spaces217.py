"""Adaptive nested local spline spaces, shared by all response heads.

Grow groups of canonical nodal functions rather than fitted residual
directions. Conditional group scores use common support moments;
only selected groups are expanded for exact profile/validation fits.
"""
from dataclasses import dataclass
import time
import numpy as np
from scipy.linalg import solve_triangular
from .linear_algebra import chol,inv
from .guarded_basis import penalty
from .moment_discovery import ShapeMoments,dense_sketch,compiled_matrix
from .moment_ledger import MomentLedger
from .fused_native import function,P,I,N
from .multioutput_basis import ProfileMoments,shared_pair_screen,accept


@dataclass(frozen=True)
class Patch:
    key: tuple  # (axis,mode,i) or (pair,mode,i,j)
    k: int
    nodes: tuple
    cell: tuple = ()

    @property
    def width(self):
        return len(self.nodes)


def family_coordinates(C,key):
    kind,mode,i,*j=key
    if kind=="axis":
        # Rank Q or clipped raw coordinates.
        u=C[1+mode][:,i];lo,hi=(-1.,1.) if mode==0 else (-2.,2.)
        return (u-lo)/(hi-lo),None,(lo,hi)
    U=C[0 if mode==0 else 3]
    return U[:,i],U[:,j[0]],None


def patch_recipes(patch,sd,d):
    kind,mode,i,*j=patch.key;k=patch.k
    out=[]
    if kind=="axis":
        w=np.eye(d)[i];kn=np.linspace(-1,1,k) if mode==0 else np.linspace(-2,2,k)
        for node,z in zip(patch.nodes,sd):
            c=np.zeros(k);c[node]=1.
            out.append(("proj",mode,w.copy(),kn.copy(),c,0.,float(z)))
    else:
        for node,z in zip(patch.nodes,sd):
            c=np.zeros(k*k);c[node]=1.
            out.append(("tensor",mode,i,j[0],k,c,0.,float(z)))
    return out


def match_norm(S,norm):
    """Norm-match sketch columns while preserving joint PSD curvature."""
    z=np.einsum("ij,ij->j",S,S)
    return S*np.sqrt(np.divide(np.maximum(norm,0),z,out=np.ones_like(z),where=z>1e-30))


def parent_families(recs,d):
    """Existing learned directions supply a coarse space on each family."""
    levels={}
    for j in range(d):
        levels[("axis",0,j)]=3;levels[("axis",1,j)]=3
    for r in recs:
        if r[0]=="tensor":
            key=("pair",r[1],r[2],r[3]);levels[key]=max(levels.get(key,0),r[4])
        elif r[0]=="proj":
            j=np.flatnonzero(r[2])
            if len(j)==1 and r[2][j[0]]==1.:
                key=("axis",r[1],int(j[0]));levels[key]=max(levels.get(key,0),len(r[3]))
        elif r[0]=="quad" and r[1]!=r[2]:
            key=("pair",0,r[1],r[2]);levels[key]=max(levels.get(key,0),2)
    return levels


def local_patches(key,k):
    """Partition fine-grid nodes into small contiguous spatial blocks."""
    if key[0]=="axis":
        for lo in range(0,k,4):
            hi=min(k,lo+4)
            nodes=tuple(range(lo,hi))
            if nodes:yield Patch(key,k,nodes,(lo,hi-1))
    else:
        for a in range(0,k,3):
            for b in range(0,k,3):
                aa=min(k,a+3);bb=min(k,b+3)
                nodes=tuple(i*k+j for i in range(a,aa) for j in range(b,bb))
                if nodes:yield Patch(key,k,nodes,(a,aa-1,b,bb-1))


def checked_support(t,u,r,k):
    t=np.ascontiguousarray(t,dtype=float);r=np.ascontiguousarray(r,dtype=float)
    u=None if u is None else np.ascontiguousarray(u,dtype=float)
    if (not isinstance(k,(int,np.integer)) or not 2<=k<=17 or t.ndim!=1
            or r.ndim!=2 or len(t)!=len(r) or not len(r)
            or not 1<=r.shape[1]<=64 or r.size>=2**31
            or not np.isfinite(t).all() or not np.isfinite(r).all()
            or (u is not None and (u.shape!=t.shape or not np.isfinite(u).all()))):
        raise ValueError("invalid node moment inputs")
    return t,u,r


def node_statistics(t,u,r,k):
    """Exact diagonal/response scan, sparse 2/4-node support."""
    t,u,r=checked_support(t,u,r,k)
    tensor=u is not None;n=len(r);a=k*k if tensor else k
    u=u if tensor else np.empty(0)
    fn=function("node_moments217",[P,P,P,N,N,N,N,P,P])
    diag=np.zeros(a);H=np.zeros((a,r.shape[1]))
    if fn is not None:
        fn(t,u,r,n,k,r.shape[1],int(tensor),diag,H)
        return diag,H
    def support(x):
        z=np.clip(x,0,1)*(k-1);i=np.minimum(z.astype(int),k-2)
        return i,z-i
    i,s=support(t)
    if tensor:
        j,v=support(u);i=i*k+j
        terms=((i,(1-s)*(1-v)),(i+1,(1-s)*v),(i+k,s*(1-v)),(i+k+1,s*v))
    else:terms=((i,1-s),(i+1,s))
    for ix,w in terms:
        diag+=np.bincount(ix,weights=w*w,minlength=a)
        for j in range(r.shape[1]):
            H[:,j]+=np.bincount(ix,weights=w*r[:,j],minlength=a)
    return diag,H


def nested_statistics(t,u,r,coarse):
    """Exact two-level node moments from one fine-grid coordinate scan."""
    fine=2*coarse-1
    t,u,r=checked_support(t,u,r,fine)
    tensor=u is not None;n=len(r)
    a=coarse*coarse if tensor else coarse;b=fine*fine if tensor else fine
    fn=function("nested_node_moments217",[P,P,P,N,N,N,N,P,P])
    if fn is None:
        return {k:node_statistics(t,u,r,k) for k in (coarse,fine)}
    D=np.zeros(a+b);H=np.zeros((a+b,r.shape[1]))
    fn(np.ascontiguousarray(t,dtype=float),np.ascontiguousarray(u,dtype=float) if tensor else np.empty(0),
       np.ascontiguousarray(r,dtype=float),n,coarse,r.shape[1],int(tensor),D,H)
    return {coarse:(D[:a],H[:a]),fine:(D[a:],H[a:])}


def fast_proposals(C,R,levels,accepted,seed):
    d=C[0].shape[1];n=len(R);mass=min(n,768)
    pairs=shared_pair_screen(C,R,seed)[:6]
    keys=[("axis",mode,j) for mode in (0,1) for j in range(d)]
    top=[("pair",mode,i,j) for _,i,j in pairs for mode in (0,1)]
    old=[key for key in levels if key[0]=="pair" and levels[key]>=5 and key not in top]
    keys+=top+old[:8]
    pool=[];cache={}
    for key in keys:
        k=17 if key[0]=="axis" or levels.get(key,0)>=9 else 9
        t,u,_=family_coordinates(C,key)
        moments=nested_statistics(t,u,R,(k+1)//2)
        for k,(norm,H) in moments.items():
            sd=np.maximum(np.sqrt(np.maximum(norm/n,0.)),.125)
            cache[key,k]=(norm,H,sd)
            # Diagonal proxy; joint conditional rank handles correlation.
            score=np.sum(H*H,axis=1)/(norm+.5*sd*sd*n/mass)
            score[norm<.5]=0.
            for p in local_patches(key,k):
                ix=tuple(i for i in p.nodes if (key,k,i) not in accepted and norm[i]>=.5)
                if ix:
                    gain=float(np.sum(score[list(ix)]))
                    if gain>1e-10:
                        pool.append((gain/(len(ix)**.35),Patch(key,k,ix,p.cell)))
    pool.sort(key=lambda v:(-v[0],v[1].key,v[1].k,v[1].nodes))
    return pool,cache


def support_indices(t,u,k):
    def axis(x):
        z=np.clip(x,0,1)*(k-1);i=np.minimum(z.astype(np.int32),k-2)
        return i,z-i
    i,s=axis(t)
    if u is None:return ((i,1-s),(i+1,s))
    j,v=axis(u);i=i*k+j
    return ((i,(1-s)*(1-v)),(i+1,(1-s)*v),(i+k,s*(1-v)),(i+k+1,s*v))


def restricted_sketch(t,u,k,nodes,ids,sign,b):
    tensor=u is not None;a=k*k if tensor else k
    t=np.ascontiguousarray(t,dtype=float);u=None if u is None else np.ascontiguousarray(u,dtype=float)
    nodes=np.asarray(nodes);ids=np.asarray(ids);sign=np.asarray(sign)
    if (not isinstance(k,(int,np.integer)) or not 2<=k<=17 or t.ndim!=1
            or not np.isfinite(t).all() or (tensor and (u.shape!=t.shape or not np.isfinite(u).all()))
            or nodes.ndim!=1 or not len(nodes) or not np.issubdtype(nodes.dtype,np.integer)
            or np.any(nodes<0) or np.any(nodes>=a) or len(np.unique(nodes))!=len(nodes)
            or ids.shape!=t.shape or not np.issubdtype(ids.dtype,np.integer)
            or sign.shape!=t.shape or not np.isfinite(sign).all() or b<1
            or np.any(ids<0) or np.any(ids>=b) or b*len(nodes)>=2**31):
        raise ValueError("invalid restricted support sketch")
    ids=np.ascontiguousarray(ids,dtype=np.int32);sign=np.ascontiguousarray(sign,dtype=float)
    mapping=np.full(a,-1,dtype=np.int32);mapping[nodes]=np.arange(len(nodes),dtype=np.int32)
    out=np.zeros((b,len(nodes)))
    fn=function("node_sketch217",[P,P,I,P,I,N,N,N,N,N,P])
    if fn is not None:
        fn(np.ascontiguousarray(t,dtype=float),np.ascontiguousarray(u,dtype=float) if tensor else np.empty(0),
           ids,sign,mapping,len(t),k,int(tensor),b,len(nodes),out)
    else:
        for ix,w in support_indices(t,u,k):
            j=mapping[ix];keep=j>=0
            np.add.at(out,(ids[keep],j[keep]),sign[keep]*w[keep])
    return out


def joint_patch_order(Q,h,groups,limit,max_groups=6):
    """Greedy exact block Schur updates on one joint PSD surrogate."""
    Q=Q.copy();h=h.copy()
    available=list(range(len(groups)));selected=[];width=0
    while available and len(selected)<max_groups:
        best=None
        for i in available:
            ix=groups[i]
            if width+len(ix)>limit:continue
            S=Q[np.ix_(ix,ix)]+.5*np.eye(len(ix))
            v=h[ix];L=chol(S)
            gain=float(np.sum(v*inv(L,v)))
            score=gain/(len(ix)**.35)
            if gain>1e-10 and (best is None or score>best[0]):
                best=(score,gain,i,L)
        if best is None:break
        score,gain,j,L=best;ix=groups[j]
        W=solve_triangular(L,Q[ix],lower=True,check_finite=False)
        z=solve_triangular(L,h[ix],lower=True,check_finite=False)
        Q-=W.T@W;h-=W.T@z
        # Symmetrize for finite precision. All remaining Schur blocks
        # are principal blocks of the original regularized PSD system.
        Q=(Q+Q.T)*.5
        selected.append((j,score,gain));width+=len(ix);available.remove(j)
    return selected


def joint_rank(A,C,R,levels,accepted,seed,beta,G,scale,limit):
    pool,cache=fast_proposals(C,R,levels,accepted,seed)
    shortlist=[];counts={}
    for _,p in pool:
        key=(p.key,p.k)
        if counts.get(key,0)>=4:continue
        shortlist.append(p);counts[key]=counts.get(key,0)+1
        if len(shortlist)>=24:break
    if not shortlist:return [],len(pool),0
    # Reuse exact preliminary diagonal and response; only sketch
    # shortlisted nodes, not all knots at the selected resolution.
    shape=ShapeMoments(R,seed+1);n=len(R);mass=min(n,768);s=mass/n
    SA=dense_sketch(A,shape.ids,shape.sign,shape.b)
    SA=match_norm(SA,np.diag(G))*np.sqrt(s)
    L=chol(SA.T@SA+np.diag(penalty(A.shape[1])))
    # Use the actual standardized residual product rather than
    # subtracting nearly equal large-location normal equations.
    grad=s*(A.T@R)-penalty(A.shape[1])[:,None]*(beta/scale)
    gr=solve_triangular(L,grad,lower=True,check_finite=False)
    families={}
    for p in shortlist:families.setdefault((p.key,p.k),[]).append(p)
    Z=[];rhs=[];groups=[];sds=[];offset=0
    for (key,k),ps in families.items():
        nodes=np.array(sorted({j for p in ps for j in p.nodes}),int)
        norm,H0,sd=cache[key,k]
        t,u,_=family_coordinates(C,key)
        S=restricted_sketch(t,u,k,nodes,shape.ids,shape.sign,shape.b)
        S=match_norm(S,norm[nodes])*((np.sqrt(s)/sd[nodes])[None,:])
        Z.append(S);rhs.append(s*H0[nodes]/sd[nodes,None])
        for p in ps:
            j=np.searchsorted(nodes,p.nodes)
            groups.append((p,offset+j));sds.append(sd[list(p.nodes)])
        offset+=len(nodes)
    Z=np.column_stack(Z);h=np.vstack(rhs)
    V=solve_triangular(L,SA.T@Z,lower=True,check_finite=False)
    Q=Z.T@Z-V.T@V;h-=V.T@gr
    chosen=joint_patch_order((Q+Q.T)*.5,h,[ix for _,ix in groups],limit)
    return [(score,gain,groups[j][0],sds[j]) for j,score,gain in chosen],len(pool),len(families)


def grow_spaces(basis,A,B,C,D,Ya,Yb,G,H,L,beta,seed,*,selection_only,history=None,
                rounds=2,budget=64,initial_added=0,started_at=None):
    """Fit guarded block expansions on inner rows, keep original ridge."""
    t=time.process_time() if started_at is None else started_at
    g=basis.grammar
    history=[] if history is None else list(history)
    parents=[];info=[];added=0
    levels=parent_families(g.active,g.d)
    accepted_nodes=set()
    sd=Ya.std(0);scale=np.where(sd>1e-12,sd,1.)
    for round_id in range(rounds):
        remaining=budget-added
        if remaining<2:break
        R=(Ya-A@beta)/scale
        limit=min(48,remaining)
        ranked,proposed,scanned=joint_rank(A,C,R,levels,accepted_nodes,seed+2170+round_id,
                                          beta,G,scale,limit)
        chosen=[];recs=[];counts=[]
        # Validate only complete spatial block prefixes.
        for score,gain,p,sds in ranked:
            if len(recs)+p.width>limit:continue
            chosen.append((p,score,gain))
            recs.extend(patch_recipes(p,sds,g.d));counts.append(len(recs))
            if len(chosen)==6:break
        if not recs:break
        U=compiled_matrix(C,recs,g.eval);W=compiled_matrix(D,recs,g.eval)
        stats=ProfileMoments(A,B,Ya,U,W,L,beta)
        ref=.5*np.sum((Yb-B@beta)**2,axis=1)
        best=None
        for j,q in enumerate(counts):
            pred=stats.predict(q);loss=.5*np.sum((Yb-pred)**2,axis=1)
            ok,gain,guard=accept(ref,loss)
            history.append(dict(kind="shared_space",round=round_id,added=initial_added+added+q,
                                gain=gain,guard=guard,accepted=bool(ok)))
            if ok and (best is None or loss.mean()<best[0]):best=(float(loss.mean()),j,q)
        rec=dict(round=round_id,proposed=proposed,families_scanned=scanned,
                 tested_width=len(recs),accepted_width=0)
        if best is None:
            info.append(rec);break
        _,j,q=best
        accepted=[p for p,_,_ in chosen[:j+1]]
        parents.extend(accepted);g.active+=recs[:q];added+=q
        for p in accepted:
            levels[p.key]=max(levels.get(p.key,0),p.k)
            accepted_nodes.update((p.key,p.k,i) for i in p.nodes)
        rec.update(accepted_width=q,patches=[dict(key=p.key,k=p.k,nodes=p.nodes,cell=p.cell) for p in accepted])
        info.append(rec)
        cross=stats.cross[:,:q]
        G=np.block([[G,cross],[cross.T,stats.gram[:q,:q]]])
        H=np.vstack([H,stats.rhs[:q]])
        beta=stats.coefficients(q)
        L=stats.factor(L,q)
        A=np.column_stack([A,U[:,:q]]);B=np.column_stack([B,W[:,:q]])
    basis.width_=len(g.active)
    diagnostics=dict(multioutput_structure="accepted" if initial_added+added else "rejected",
                     history211=history,inner_rows=len(Ya),validation_rows=len(Yb),
                     selected_structure="shared_space" if added else "reference",
                     extra_shapes=initial_added+added,space217=info,
                     space_groups=len(parents),space_nodes=added,
                     space_resolutions=sorted({p.k for p in parents}),
                     compile_cpu=time.process_time()-t)
    if not initial_added+added:
        return None,diagnostics
    G+=B.T@B;H+=B.T@Yb
    if selection_only:
        return (basis,MomentLedger(G,H,len(Ya)+len(Yb)),diagnostics),diagnostics
    z=np.ascontiguousarray(inv(chol(G+np.diag(penalty(len(G)))),H))
    gm=float(np.max(abs(G@z-H+penalty(len(G))[:,None]*z)))
    if not np.isfinite(z).all() or not np.isfinite(gm) or gm>1e-7+1e-9*np.max(abs(H)):
        return None,dict(multioutput_structure="numerical_fallback")
    diagnostics.update(solver="shared_space_quadratic",converged=True,gradient_inf=gm)
    return (basis,z,diagnostics),diagnostics
