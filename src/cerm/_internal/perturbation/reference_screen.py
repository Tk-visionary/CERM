"""One finest-cell histogram, exact aggregated LOO scores at four
nested resolutions. No per-row LOO predictions or repeated bin scans.
Equivalent in real arithmetic to Stage84's fixed-cell proxy, not an
exact guarantee of the best kNN subspace."""
from itertools import combinations
import numpy as np

def cell_score(h,g,s):
    den=g+1.
    return float(np.sum(2*(h*h-s)/den-((g-2)*h*h+s)/(den*den)))

def moments(I,e,axes):
    if len(axes)==1:
        idx=I[:,axes[0]];shape=(64,)
    else:
        idx=I[:,axes[0]]*64+I[:,axes[1]];shape=(64,64)
    p=int(np.prod(shape))
    return [np.bincount(idx,weights=w,minlength=p).reshape(shape) for w in (e,None,e*e)]

def reduce(a):
    if a.ndim==1:return a.reshape(-1,2).sum(1)
    m=a.shape[0]//2
    return a.reshape(m,2,m,2).sum(axis=(1,3))

def screen(G,r,seed):
    rng=np.random.default_rng(seed+8400)
    i=np.sort(rng.choice(G.n,min(8192,G.n),replace=False))
    e=r[i];n=len(i);valid=np.flatnonzero(np.ptp(G.X,axis=0)>1e-12).tolist()
    if not valid:return [],dict(screened=0)
    low=(np.quantile(G.X,.05,axis=0)-G.center)/G.span
    bins=[np.minimum((np.clip(z,0,1)*64).astype(np.int32),63) for z in (G.raw[i]-low,G.rank[i])]
    scores=[]
    def score(mode,axes):
        h,g,s=moments(bins[mode],e,axes)
        best=-np.inf
        for j in range(4):
            best=max(best,cell_score(h,g,s)/n)
            if j<3:h,g,s=reduce(h),reduce(g),reduce(s)
        return best,mode,axes,(1.,)*len(axes)
    for j in valid:
        for mode in (0,1):scores.append(score(mode,(j,)))
    if len(valid)<=16:pairs=list(combinations(valid,2))
    else:
        top=list(dict.fromkeys(s[2][0] for s in sorted(scores,key=lambda s:-s[0])))[:10]
        pairs=set(combinations(sorted(top),2))
        for _ in range(24):
            a,b=sorted(rng.choice(valid,2,replace=False));pairs.add((int(a),int(b)))
        pairs=sorted(pairs)
    for a,b in pairs:
        for mode in (0,1):scores.append(score(mode,(a,b)))
    scores.sort(key=lambda x:(-x[0],x[1],x[2]))
    chosen=[]
    for s in scores:
        if s[2] not in [z[2] for z in chosen]:chosen.append(s)
        if len(chosen)==4:break
    for s in chosen[:2].copy():chosen.append(next(z for z in scores if z[2]==s[2] and z[1]!=s[1]))
    return chosen,dict(screened=len(scores),pilot_rows=n,cell_scores=4*len(scores),
        finest_histograms=len(scores),top=[dict(gain=s[0],mode=s[1],axes=s[2]) for s in chosen])
