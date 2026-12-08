from .growth import *
from .fast_initial_stats import pairs,matrix as fastmat
from .lazy_fast import LazyGram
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
    scores=pairs(R,r)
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
    cap=max(len(base),min(128,1+9*g.d))
    groups=[r for r in groups if len(base)+len(r)<=cap]
    widths=[len(r) for r in groups];off=np.r_[0,np.cumsum(widths)]
    PP=fastmat(pc,[r for rs in groups for r in rs],g.eval)
    P=[PP[:,off[j]:off[j+1]] for j in range(len(groups))]
    baseP=g.matrix(pc,base)
    Pnorm=[] if mode=="lazy" else [np.sum(z*z,axis=0) for z in P]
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
    pilot=None if mode=="lazy" else GrowingGram(baseP,py,max(.003,lam*len(ix)/len(a)),cap)
    # Screen entire pilot pool using a single BLAS product, then compute
    # only shortlisted conditional blocks. Keep accepted pilot Gram.
    PP=np.ascontiguousarray(PP)
    bounds=np.r_[0,np.cumsum([z.shape[1] for z in P])]
    PN=None if mode=="lazy" else np.concatenate(Pnorm)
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
        lazy=LazyGram(baseP,py,P,max(.003,lam*len(ix)/len(a)),packed=PP)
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
