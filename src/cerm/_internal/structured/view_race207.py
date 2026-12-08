"""Experimental adaptive residual-view shortlist.

Pilot ranking is approximate; full validation scores and mixture weights
for retained views use every validation row. No outer-test labels.
"""
import os
import numpy as np
from scipy.spatial import cKDTree
from .fast_neighbors import predictions
from .batch_score import score


def policy():
    return os.environ.get("CERM_VIEW_RACE_207","off")


def shortlist(geos,r,e,eps,seed):
    n=len(e)
    if n<384 or len(geos)<=6:
        return None
    pilot=min(384,max(128,int(4*np.sqrt(n))))
    order=np.random.default_rng(seed+20791).permutation(n)
    a,b=order[:pilot],order[pilot:]
    if len(b)<128:
        return None
    prelim=[]
    visits=0
    for j,(key,U,W) in enumerate(geos):
        tree=cKDTree(U)
        ne=tree.query(W[a],k=min(len(U),64),eps=eps if U.shape[1]>2 else 0.,workers=1)
        opts=predictions(U,W[a],r,(8,16,32,64),True,False,neighbors=ne)
        gain=max(z[0] for z in score(e[a],opts))
        h=[]
        for ids in (slice(0,pilot//2),slice(pilot//2,None)):
            h.append(max(z[0] for z in score(e[a][ids],{k:v[ids] for k,v in opts.items()})))
        prelim.append((gain,j,tree,opts,h));visits+=len(a)
    rank=sorted(prelim,key=lambda z:(-z[0],z[1]))
    keep={z[1] for z in rank[:4]}
    # Promote the strongest candidate of each disjoint pilot half.
    # When the pilot's best gain is nonpositive, preserve six views.
    for half in (0,1):
        keep.add(max(prelim,key=lambda z:(z[4][half],-z[1]))[1])
    if rank[0][0]<=0:
        keep.update(z[1] for z in rank[:6])
    top=[z for z in prelim if z[1] in keep]
    del prelim,rank
    pool=[]
    for _,j,tree,p,_ in sorted(top,key=lambda z:z[1]):
        key,U,W=geos[j]
        ne=tree.query(W[b],k=min(len(U),64),eps=eps if U.shape[1]>2 else 0.,workers=1)
        q=predictions(U,W[b],r,(8,16,32,64),True,False,neighbors=ne)
        visits+=len(b);opts={}
        for k,v in p.items():
            z=np.empty(n);z[a]=v;z[b]=q[k];opts[k]=z
        pool.extend((g,(key,*k),v,amp) for g,k,v,amp in score(e,opts))
    pool.sort(key=lambda z:z[0],reverse=True)
    null=(0.,None,np.zeros(n),0.)
    return max([null,*pool],key=lambda z:z[0]),pool,dict(
        queries=visits,full_views=len(top),pruned=len(geos)-len(top),
        total_views=len(geos),full_queries=len(geos)*n,pilot=pilot)
