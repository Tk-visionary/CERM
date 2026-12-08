"""Unified competition between learned directions and local spline spaces.

All candidates in a round share one sketch, actual residual RHS, and
conditional Schur operator. Coarse moment blocks are exact restrictions
of fine-grid blocks. Only accepted directions/whole patches are rendered.
"""
from dataclasses import dataclass
from collections import OrderedDict
from functools import lru_cache
import time
import numpy as np
from scipy.linalg import solve_triangular,svd
from scipy.sparse import csr_matrix,kron
from .growth import hats
from .linear_algebra import chol,inv
from .guarded_basis import penalty
from .moment_discovery import ShapeMoments,dense_sketch,candidate_moments,compiled_matrix
from .moment_ledger import MomentLedger
from .logarithmic_search import spline_normalization,spline_stats
from .fused_native import function,P,N
from .multioutput_basis import ProfileMoments,shared_pair_screen,accept
from .shared_spaces217 import (Patch,patch_recipes,family_coordinates,parent_families,
                               local_patches,node_statistics,restricted_sketch,match_norm)


@lru_cache(maxsize=8)
def prolongation(coarse,tensor):
    """Finer nodal values of each coarser hat; 2/4 entries per row."""
    P=csr_matrix(hats(np.linspace(0,1,2*coarse-1),coarse))
    return kron(P,P,format="csr") if tensor else P



class FamilyLedger:
    """Reuse exact geometry across levels and residual rounds.

    Cache only label-independent Gram/sketch arrays. The cheap broad
    scan needs no sketch. Restrict the fine Gram/response to the
    coarse grid; compute fine sketches lazily on shortlisted families.
    """
    def __init__(self,seed,cap_bytes=48*1024**2):
        self.seed=seed;self.cap=cap_bytes;self.cache=OrderedDict()
        self.bytes=0;self.peak=0;self.scans=0;self.hits=0
        self.restrictions=0;self.sketch_scans=0;self.sketch_hits=0

    @staticmethod
    def size(v):
        return sum(a.nbytes for a in v if a is not None)

    def put(self,code,value):
        if code in self.cache:self.bytes-=self.size(self.cache.pop(code))
        size=self.size(value)
        if size>self.cap:return
        while self.cache and self.bytes+size>self.cap:
            _,v=self.cache.popitem(last=False);self.bytes-=self.size(v)
        self.cache[code]=value;self.bytes+=size;self.peak=max(self.peak,self.bytes)

    def scan(self,R,key,t,u,k):
        code=key,k;P0=prolongation((k+1)//2,u is not None)
        if code in self.cache:
            G,Gc,S=self.cache[code];self.cache.move_to_end(code)
            _,H=node_statistics(t,u,R,k);self.hits+=1
        else:
            # The native sparse moment kernel allocates only knot
            # moments. Bound the compiler-free dense fallback by rows.
            if function("spline_moments212",[P,P,P,N,N,N,N,P,P]) is not None:
                G,H=spline_stats(t,u,R,k)
            else:
                a=k if u is None else k*k
                G=np.zeros((a,a));H=np.zeros((a,R.shape[1]))
                for lo in range(0,len(R),512):
                    hi=min(lo+512,len(R));g,h=spline_stats(t[lo:hi],None if u is None else u[lo:hi],R[lo:hi],k)
                    G+=g;H+=h
            Gc=(P0.T@(P0.T@G).T).T;S=None
            self.put(code,(G,Gc,S));self.scans+=1
        Hc=P0.T@H
        self.restrictions+=1
        return G,H,Gc,Hc

    def detailed(self,shape,key,t,u,k,stats):
        G,H,Gc,Hc=stats;code=key,k
        S=self.cache[code][2] if code in self.cache else None
        if S is None:
            S=restricted_sketch(t,u,k,np.arange(len(G)),shape.ids,shape.sign,shape.b)
            self.put(code,(G,Gc,S));self.sketch_scans+=1
        else:
            self.cache.move_to_end(code);self.sketch_hits+=1
        P0=prolongation((k+1)//2,u is not None)
        Sc=(P0.T@S.T).T
        return ((k+1)//2,Gc,Hc,Sc),(k,G,H,S)


@dataclass
class Candidate:
    recs: list
    sketch: np.ndarray
    norm: np.ndarray
    rhs: np.ndarray
    kind: str
    key: tuple
    k: int
    nodes: tuple=()
    score: float=0.

    @property
    def width(self):
        return len(self.recs)


def proxy(norm,h,mass_fraction):
    return float(np.sum(np.sum(h*h,axis=1)/(norm+.5/mass_fraction)))


def learned(G,H,S,key,k,bounds,d,n,mass):
    kind,mode,i,*j=key;f=mass/n
    if kind=="axis":
        D=np.diff(np.eye(k),n=2,axis=0)
        P=.5*np.eye(k)+.25*D.T@D
    else:P=.75*np.eye(k*k)
    z=inv(chol(f*G+P),f*H)
    U,s,_=svd(z,full_matrices=False,check_finite=False)
    for c,v in zip(U[:,:2].T,s[:2]):
        if v<1e-10:continue
        mu,sd=spline_normalization(G,c,n)
        if sd<=1e-7:continue
        if kind=="axis":
            rec=("proj",mode,np.eye(d)[i],np.linspace(*bounds,k),c.copy(),mu,sd)
        else:rec=("tensor",mode,i,j[0],k,c.copy(),mu,sd)
        w=(c-mu)/sd
        # Normalize without clipping: use a larger scale when the
        # direction would saturate. Its span is preserved, not the
        # old clipped basis or ridge scale. Avoid a separate row scan.
        if np.max(abs(w))>8.:
            sd=max(sd,float(np.max(abs(c-mu)))/8.)
            rec=(*rec[:-1],sd);w=(c-mu)/sd
        Z=(S@w)[:,None];norm=np.array([max(0.,float(w@G@w))]);h=(w@H)[None,:]
        score=proxy(norm,h,f)
        if score>1e-10:
            yield Candidate([rec],Z,norm,h,"direction",key,k,score=score)


def patch_candidates(G,H,S,key,k,d,n,mass,accepted,*,power=.5):
    norm=np.diag(G);sd=np.maximum(np.sqrt(np.maximum(norm/n,0.)),.125)
    score=np.sum(H*H,axis=1)/(norm+.5*sd**2*n/mass)
    choices=[]
    for p in local_patches(key,k):
        ix=tuple(i for i in p.nodes if norm[i]>=.5 and (key,k,i) not in accepted)
        if not ix:continue
        gain=float(np.sum(score[list(ix)]))/len(ix)**power
        if gain>1e-10:choices.append((gain,ix,p.cell))
    choices.sort(key=lambda v:(-v[0],v[1]))
    # Keep only a small number per family/resolution in the broad scan.
    for gain,ix,cell in choices[:4]:
        jj=np.asarray(ix);s=sd[jj]
        yield Candidate(patch_recipes(Patch(key,k,ix,cell),s,d),S[:,jj]/s,
                        norm[jj]/s**2,H[jj]/s[:,None],"patch",key,k,ix,gain)


def collect(C,R,g,levels,accepted,ledger,*,round_id,mode,power):
    n,d=C[0].shape;mass=min(n,768);f=mass/n
    shape=ShapeMoments(R,ledger.seed)
    pairs=shared_pair_screen(C,R,ledger.seed+round_id)
    keys=[("axis",mode,j) for mode in (0,1) for j in range(d)]
    top=[("pair",mode,i,j) for _,i,j in pairs[:6] for mode in (0,1)]
    old=[key for key in levels if key[0]=="pair" and levels[key]>=5 and key not in top]
    keys+=top+old[:4]
    # First screen families using cheap exact node diagonal/response
    # moments. Construct full support geometry only for the shortlist.
    screen=[]
    for key in keys:
        k=17 if key[0]=="axis" or levels.get(key,0)>=9 else 9
        t,u,bounds=family_coordinates(C,key)
        if np.ptp(t)<1e-8 or (u is not None and np.ptp(u)<1e-8):continue
        stats=ledger.scan(R,key,t,u,k)
        G,H,Gc,Hc=stats
        gain=0.
        for norm,H0 in ((np.diag(Gc),Hc),(np.diag(G),H)):
            H=H0
            sd=np.maximum(np.sqrt(np.maximum(norm/n,0.)),.125)
            z=np.sum(H*H,axis=1)/(norm+.5*sd**2/f);z[norm<.5]=0.
            # Shared global and spatial signal proxies.
            score=max(float(z.sum()/np.sqrt(max(1,np.count_nonzero(norm>=.5)))),
                      float(z.max(initial=0.)))
            gain=max(gain,score)
        if gain>1e-10:screen.append((gain,key,k,t,u,bounds,stats))
    screen.sort(key=lambda z:-z[0])
    selected=[];counts={"axis":0,"pair":0}
    cap=4 if mode=="lean" else 6
    for v in screen:
        kind=v[1][0]
        if counts[kind]>=cap:continue
        counts[kind]+=1;selected.append(v)
    singles=[];patches=[]
    for _,key,k,t,u,bounds,stats in selected:
        for resolution,G,H,S in ledger.detailed(shape,key,t,u,k,stats):
            singles.extend(learned(G,H,S,key,resolution,bounds,d,n,mass))
            patches.extend(patch_candidates(G,H,S,key,resolution,d,n,mass,accepted,power=power))
        singles.sort(key=lambda v:-v.score);del singles[48:]
        patches.sort(key=lambda v:-v.score);del patches[16:]
    active={r for r in g.active if r[0] in ("hinge","quad")}
    primitive=[("hinge",j,v) for j in range(d) for v in (.125,.25,.375,.625,.875)]
    primitive += [("quad",j,j) for j in range(d)]
    primitive += [("quad",i,j) for _,i,j in pairs[:32]]
    primitive=[r for r in primitive if r not in active]
    if primitive:
        S,norm,H=candidate_moments(C,primitive,R,shape.ids,shape.sign,shape.b,g.eval)
        score=np.sum(H*H,axis=1)/(norm+.5/f)
        for j in np.argsort(-score,kind="stable")[:48]:
            if score[j]>1e-10:
                singles.append(Candidate([primitive[j]],S[:,j:j+1],norm[j:j+1],H[j:j+1],
                                         "primitive",(),0,score=float(score[j])))
    singles.sort(key=lambda v:-v.score);del singles[48:]
    return shape,singles+patches,dict(candidate_groups=len(singles)+len(patches),
                shortlisted_directions=len(singles),shortlisted_patches=len(patches),
                family_count=len(keys),detailed_families=len(selected),primitive_candidates=len(primitive))


def block_order(Q,h,groups,limit,*,power=.5):
    """Joint greedy Schur elimination, vectorized singleton scores."""
    Q=(Q+Q.T)*.5;h=h.copy()
    small=np.array([i for i,ix in enumerate(groups) if len(ix)==1],int)
    col=np.array([groups[i][0] for i in small],int)
    blocks={}
    for i,ix in enumerate(groups):
        if len(ix)>1:blocks.setdefault(len(ix),[]).append(i)
    blocks={k:(np.array(v,int),np.stack([groups[i] for i in v])) for k,v in blocks.items()}
    available=np.ones(len(groups),bool);out=[];width=0
    while width<limit:
        best=None
        if len(small):
            den=np.maximum(Q[col,col]+.5,.5)
            v=np.sum(h[col]**2,axis=1)/den
            v[~available[small]]=-np.inf
            j=int(np.argmax(v))
            if v[j]>1e-10:
                best=(float(v[j]),float(v[j]),int(small[j]),None)
        for k,(gi,ix) in blocks.items():
            if width+k>limit:continue
            keep=available[gi]
            if not np.any(keep):continue
            jj=ix[keep];gids=gi[keep]
            B=Q[jj[:,:,None],jj[:,None,:]]+.5*np.eye(k)
            v=h[jj];z=np.linalg.solve(B,v)
            gain=np.einsum("ijk,ijk->i",v,z)
            i=int(np.argmax(gain));value=float(gain[i]);score=value/k**power
            if value>1e-10 and (best is None or score>best[0]):
                best=score,value,int(gids[i]),chol(B[i])
        if best is None:break
        score,gain,j,L=best;ix=groups[j]
        if L is None:
            root=np.sqrt(max(Q[ix[0],ix[0]]+.5,.5));W=Q[ix]/root;v=h[ix]/root
        else:
            W=solve_triangular(L,Q[ix],lower=True,check_finite=False)
            v=solve_triangular(L,h[ix],lower=True,check_finite=False)
        Q-=W.T@W;h-=W.T@v
        Q=(Q+Q.T)*.5
        available[j]=False;width+=len(ix);out.append((j,gain,score))
    return out


def rank(A,G,R,beta,scale,shape,candidates,limit,power):
    f=min(768,len(R))/len(R)
    SA=match_norm(dense_sketch(A,shape.ids,shape.sign,shape.b),np.diag(G))*np.sqrt(f)
    S=np.column_stack([z.sketch for z in candidates])
    S=match_norm(S,np.concatenate([z.norm for z in candidates]))*np.sqrt(f)
    h=np.vstack([z.rhs for z in candidates])*f
    L=chol(SA.T@SA+np.diag(penalty(A.shape[1])))
    W=solve_triangular(L,SA.T@S,lower=True,check_finite=False)
    grad=f*(A.T@R)-penalty(A.shape[1])[:,None]*(beta/scale)
    h-=W.T@solve_triangular(L,grad,lower=True,check_finite=False)
    Q=S.T@S-W.T@W
    ends=np.r_[0,np.cumsum([z.width for z in candidates])]
    groups=[np.arange(a,b) for a,b in zip(ends[:-1],ends[1:])]
    return [candidates[j] for j,_,_ in block_order(Q,h,groups,limit,power=power)]


def grow_unified(basis,A,B,C,D,Ya,Yb,G,H,L,beta,seed,*,selection_only,mode,started_at):
    g=basis.grammar;p0=len(g.active);history=[];rounds=[];kinds=[];added=0
    levels=parent_families(g.active,g.d);accepted=set()
    sd=Ya.std(0);scale=np.where(sd>1e-12,sd,1.)
    geometry=FamilyLedger(seed+2181)
    budget=48 if mode=="lean" else 72
    power=.5
    reuse=bool(np.all(abs(Ya.mean(0))<=1e4*scale))
    for it in range(2 if mode=="lean" else 3):
        R=(Ya-A@beta)/scale
        try:
            shape,pool,info=collect(C,R,g,levels,accepted,geometry,round_id=it,mode=mode,power=power)
            if not pool:break
            groups=rank(A,G,R,beta,scale,shape,pool,min(24,budget-added),power)
            if not groups:break
        except (np.linalg.LinAlgError,MemoryError):
            rounds.append(dict(round=it,accepted_width=0,status="numerical_or_workspace_stop"))
            break
        recs=[r for z in groups for r in z.recs]
        rhs=np.vstack([z.rhs for z in groups])*scale if reuse else None
        U=compiled_matrix(C,recs,g.eval);V=compiled_matrix(D,recs,g.eval)
        try:stats=ProfileMoments(A,B,Ya,U,V,L,beta,residual_rhs=rhs)
        except np.linalg.LinAlgError:
            rounds.append(dict(round=it,accepted_width=0,status="profile_stop"))
            break
        ref=.5*np.sum((Yb-B@beta)**2,axis=1)
        ends=np.cumsum([z.width for z in groups])
        # Only whole blocks; bounded number of validation profiles.
        counts=sorted({int(ends[min(np.searchsorted(ends,q),len(ends)-1)]) for q in (4,8,16,24,32)})
        best=None
        for q in counts:
            pred=stats.predict(q);loss=.5*np.sum((Yb-pred)**2,axis=1)
            ok,gain,guard=accept(ref,loss)
            history.append(dict(kind="unified",round=it,added=added+q,gain=gain,guard=guard,accepted=bool(ok)))
            if ok and (best is None or loss.mean()<best[0]):best=float(loss.mean()),q
        info.update(round=it,tested_width=len(recs),accepted_width=0)
        if best is None:rounds.append(info);break
        _,q=best;j=int(np.searchsorted(ends,q))+1
        chosen=groups[:j]
        info.update(accepted_width=q,selected=[
            dict(kind=z.kind,key=z.key,k=z.k,nodes=z.nodes,width=z.width,
                 parent_level=levels.get(z.key,0)) for z in chosen])
        rounds.append(info)
        for z in chosen:
            kinds.extend([z.kind]*z.width)
            if z.key:levels[z.key]=max(levels.get(z.key,0),z.k)
            accepted.update((z.key,z.k,i) for i in z.nodes)
        g.active+=recs[:q];added+=q
        cross=stats.cross[:,:q]
        G=np.block([[G,cross],[cross.T,stats.gram[:q,:q]]])
        H=np.vstack([H,stats.rhs[:q]])
        beta=stats.coefficients(q);L=stats.factor(L,q)
        A=np.column_stack([A,U[:,:q]]);B=np.column_stack([B,V[:,:q]])
        if added>=budget:break
    q=sum(x=="patch" for x in kinds)
    diag=dict(multioutput_structure="accepted" if added else "rejected",history211=history,
              selected_structure="unified_space",extra_shapes=added,space_nodes=q,unified218=rounds,
              learned_directions218=sum(x=="direction" for x in kinds),primitives218=sum(x=="primitive" for x in kinds),
              family_scans218=geometry.scans,family_reuses218=geometry.hits,coarse_restrictions218=geometry.restrictions,
              geometry_cache_bytes218=geometry.peak,sketch_scans218=geometry.sketch_scans,sketch_reuses218=geometry.sketch_hits,inner_rows=len(Ya),validation_rows=len(Yb),
              compile_cpu=time.process_time()-started_at)
    if not added:
        # Caller compiles the existing reference fallback on all pilot rows.
        return None,diag
    # Move canonical local nodes to suffix for Stage217's exact
    # complement accumulator; permute pilot equations consistently.
    perm=np.array(list(range(p0))+[p0+i for i,x in enumerate(kinds) if x!="patch"]+
                  [p0+i for i,x in enumerate(kinds) if x=="patch"],int)
    G+=B.T@B;H+=B.T@Yb
    G=G[np.ix_(perm,perm)];H=H[perm]
    g.active=[g.active[i] for i in perm];basis.width_=len(g.active)
    if selection_only:return (basis,MomentLedger(G,H,len(Ya)+len(Yb)),diag),diag
    try:z=np.ascontiguousarray(inv(chol(G+np.diag(penalty(len(G)))),H))
    except np.linalg.LinAlgError:return None,dict(multioutput_structure="numerical_fallback")
    gm=float(np.max(abs(G@z-H+penalty(len(G))[:,None]*z)))
    if not np.isfinite(z).all() or not np.isfinite(gm) or gm>1e-7+1e-9*np.max(abs(H)):
        return None,dict(multioutput_structure="numerical_fallback")
    diag.update(solver="unified_space_quadratic",converged=True,gradient_inf=gm)
    return (basis,z,diag),diag
