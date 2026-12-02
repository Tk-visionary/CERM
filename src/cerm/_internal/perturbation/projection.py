import numpy as np


from scipy import sparse as sp


from scipy.linalg import cholesky, cho_solve, solve_triangular


from . import basis as R




def coord(G,mode):
    # Fixed coordinate convention; raw clipping prevents a few outliers
    # determining all directions. This does not use held-out rows/labels.
    return np.clip(G.raw,-3.,3.) if mode==0 else 2*G.rank-1


def canonical(w):
    w=np.asarray(w,float);w=w/(np.linalg.norm(w)+1e-30)
    if w[np.argmax(abs(w))]<0:w=-w
    return w


def propose(G,r,seed,cap=4,target=None):
    rng=np.random.default_rng(seed+10101)
    ix=np.sort(rng.choice(G.n,min(G.n,4096),replace=False))
    rr=r[ix]-np.mean(r[ix]);scale=np.sqrt(np.mean(rr*rr))+1e-12
    rr=np.clip(rr/scale,-4.,4.)
    pool=[]
    for mode in (0,1):
        Z=coord(G,mode)[ix];mu=Z.mean(0);Z=Z-mu
        cov=Z.T@Z/len(Z)
        ev,U=np.linalg.eigh(cov)
        W=(U*(1/np.sqrt(np.maximum(ev,.03))))@U.T
        T=Z@W
        M=T.T@(T*rr[:,None])/len(T)
        d,e=np.linalg.eigh(M)
        dirs=[W@e[:,j] for j in np.argsort(-abs(d),kind='stable')[:4]]
        # Sliced inverse regression supplies directions for effects whose
        # signed second moment cancels. These are proposals, not final fits.
        cuts=np.unique(np.quantile(rr,np.linspace(0,1,9)))
        groups=np.searchsorted(cuts[1:-1],rr,side='right')
        J=np.zeros_like(cov)
        for k in np.unique(groups):
            mask=groups==k;g=T[mask].mean(0)
            J+=mask.mean()*np.outer(g,g)
        d,e=np.linalg.eigh(J)
        dirs.extend(W@e[:,j] for j in np.argsort(-d,kind='stable')[:3])
        if target is not None:
            yy=np.asarray(target)[ix]
            yc=np.unique(np.quantile(yy,np.linspace(0,1,9)))
            yg=np.searchsorted(yc[1:-1],yy,side='right');J=np.zeros_like(cov)
            for k in np.unique(yg):
                mask=yg==k;g=T[mask].mean(0)
                J+=mask.mean()*np.outer(g,g)
            d,e=np.linalg.eigh(J)
            dirs.extend(W@e[:,j] for j in np.argsort(-d,kind='stable')[:3])
        # A few sparse oblique pair directions protect against dense
        # moment estimates being diluted by irrelevant dimensions.
        M=Z.T@(Z*rr[:,None])/len(Z)
        np.fill_diagonal(M,0)
        ii,jj=np.unravel_index(np.argsort(-abs(M).ravel(),kind='stable'),M.shape)
        pairs=[]
        for i,j in zip(ii,jj):
            if i<j and (int(i),int(j)) not in pairs:pairs.append((int(i),int(j)))
            if len(pairs)==3:break
        for i,j in pairs:
            for s in (-1.,1.):
                w=np.zeros(G.d);w[i]=1.;w[j]=s;dirs.append(w)
        seen=[]
        for raw in dirs:
            w=canonical(raw)
            if any(abs(w@a)>.995 for a in seen):continue
            seen.append(w)
            t=Z@w;kn=np.unique(np.quantile(t,np.linspace(0,1,17)))
            if len(kn)<4:continue
            ids=np.searchsorted(kn[1:-1],t,side='right')
            count=np.bincount(ids,minlength=16)
            h=np.bincount(ids,weights=rr,minlength=16)
            score=float(np.sum(h*h/(count+10.)))
            pool.append((score,mode,w.tolist()))
    pool.sort(key=lambda a:-a[0])
    selected=[]
    for score,mode,w in pool:
        w=np.array(w)
        if any(mode==a['mode'] and abs(w@np.array(a['direction']))>.95 for a in selected):continue
        selected.append(dict(mode=int(mode),direction=w.tolist(),k=17))
        if len(selected)>=cap:break
    return selected,dict(pilot_rows=len(ix),candidates=len(pool),scores=[z[0] for z in pool[:cap]])


def projected(G,V,blocks):
    Q=G.transform(V);AA=[];BB=[]
    for b in blocks:
        w=np.asarray(b['direction']);mode=b['mode'];k=b['k']
        Z=coord(G,mode);VZ=np.clip(Q[0],-3.,3.) if mode==0 else 2*Q[1]-1
        x=Z@w;q=VZ@w
        knots,indices=np.unique(np.quantile(x,np.linspace(0,1,k)),return_index=True)
        if len(knots)==1:
            tx=np.full(len(x),.5);tq=np.full(len(q),.5)
        else:
            tx=np.interp(x,knots,indices/(k-1));tq=np.interp(q,knots,indices/(k-1))
        AA.append(R.lattice(tx[:,None],k));BB.append(R.lattice(tq[:,None],k))
    if not AA:return sp.csr_matrix((G.n,0)),sp.csr_matrix((len(V),0))
    return sp.hstack(AA,format='csr'),sp.hstack(BB,format='csr')
