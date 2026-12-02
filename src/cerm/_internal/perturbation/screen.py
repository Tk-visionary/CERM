"""Batch score Stage86 histograms in native code. Retain exactly
the reference candidate set; recompute near ties with reference."""
import ctypes as C
from pathlib import Path
import numpy as np
from itertools import combinations
from . import reference_screen as S
from .native import Library
lib=Library("screen.c")
I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
F=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.batch.argtypes=[C.c_int,C.c_int,C.c_int,I,I,F,F,F];lib.batch.restype=None
def batch(I,e,e2,axes):
    pairs=np.ascontiguousarray([(a[0],a[1] if len(a)==2 else -1) for a in axes],np.int32)
    out=np.empty(len(axes))
    if len(axes):lib.batch(I.shape[1],I.shape[0],len(axes),I,pairs,e,e2,out)
    return out
def screen(G,r,seed):
    rng=np.random.default_rng(seed+8400)
    i=np.sort(rng.choice(G.n,min(8192,G.n),replace=False))
    e=np.ascontiguousarray(r[i]);e2=e*e;n=len(i)
    valid=np.flatnonzero(np.ptp(G.X,axis=0)>1e-12).tolist()
    if not valid:return [],dict(screened=0)
    bins=[np.ascontiguousarray(np.minimum((np.clip(z,0,1)*64).astype(np.int32),63).T) for z in (G.raw[i]-G.low,G.rank[i])]
    scores=[]
    def scan(axes):
        a,b=[batch(I,e,e2,axes) for I in bins]
        for j,ax in enumerate(axes):
            scores.extend([(float(a[j]),0,ax,(1.,)*len(ax)),(float(b[j]),1,ax,(1.,)*len(ax))])
    scan([(j,) for j in valid])
    tol=1e-12*max(1.,float(np.mean(e2)))
    if len(valid)<=16:pairs=list(combinations(valid,2))
    else:
        rank=sorted(scores,key=lambda s:-s[0])
        if any(abs(a[0]-b[0])<=tol for a,b in zip(rank[:20],rank[1:21])):return S.screen(G,r,seed)
        top=list(dict.fromkeys(s[2][0] for s in rank))[:10]
        pairs=set(combinations(sorted(top),2))
        for _ in range(24):
            a,b=sorted(rng.choice(valid,2,replace=False));pairs.add((int(a),int(b)))
        pairs=sorted(pairs)
    scan(pairs)
    scores.sort(key=lambda x:(-x[0],x[1],x[2]))
    if any(abs(a[0]-b[0])<=tol for a,b in zip(scores[:12],scores[1:13])):return S.screen(G,r,seed)
    chosen=[]
    for s in scores:
        if s[2] not in [z[2] for z in chosen]:chosen.append(s)
        if len(chosen)==4:break
    for s in chosen[:2].copy():chosen.append(next(z for z in scores if z[2]==s[2] and z[1]!=s[1]))
    return chosen,dict(screened=len(scores),pilot_rows=n,cell_scores=4*len(scores),finest_histograms=len(scores),top=[dict(gain=s[0],mode=s[1],axes=s[2]) for s in chosen])
