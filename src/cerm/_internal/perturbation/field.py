"""Adaptive disjoint regional dictionaries on a fixed parent.
Pilot split tree with sibling histogram subtraction; leaf
polynomial choices on actual training residual. Reuse every
unchanged leaf across checkpoints. No outer target access."""
import heapq
import numpy as np
from . import region as R
from . import basis as E
from . import metric as M
from .donor_utils import groups
from .donor import Donor
BINS=32

def tree(G,r,seed,maximum=256):
    n,d=G.rank.shape
    Z=np.ascontiguousarray(2*G.rank-1)
    I=np.ascontiguousarray(np.minimum((G.rank*BINS).astype(np.int32),BINS-1),np.uint8)
    r=np.ascontiguousarray(r)
    ids=np.sort(np.random.default_rng(seed+11300).choice(n,min(8192,n),replace=False)).astype(np.int32)
    scanned=[0]
    def hist(ix):
        H=np.zeros((d,BINS,2+3*d));ix=np.ascontiguousarray(ix,np.int32)
        R.lib.hist(n,d,BINS,len(ix),ix,I,Z,r,H);scanned[0]+=len(ix);return H
    H=hist(ids);nodes=[(ids,H)];heap=[];splits=[];noise=float(np.mean(r*r))
    def push(a):
        z=R.candidate(nodes[a][1],16,noise)
        if z:heapq.heappush(heap,(-z[0],a,z[1],z[2]))
    push(0)
    while heap and len(splits)<maximum-1:
        _,a,j,k=heapq.heappop(heap);ix,H=nodes[a];ok=I[ix,j]<k;left=ix[ok];right=ix[~ok]
        if len(left)<=len(right):hl=hist(left);hr=H-hl
        else:hr=hist(right);hl=H-hr
        l=len(nodes);h=l+1;nodes.extend(((left,hl),(right,hr)));splits.append((a,j,k,l,h));push(l);push(h)
        nodes[a]=None
    return splits,dict(pilot=len(ids),scanned_rows=scanned[0],leaves=len(splits)+1)

def partition(X,splits):
    nodes={0:np.arange(len(X),dtype=np.intp)}
    for a,j,k,l,h in splits:
        ix=nodes[a];ok=X[ix,j]*BINS<k
        nodes[l]=ix[ok];nodes[h]=ix[~ok]
    return nodes

def leaves(splits):
    live={0}
    for a,j,k,l,h in splits:live.remove(a);live.update((l,h))
    return sorted(live)

def coordinates(Q):
    # raw and rank alternatives; bounded tails
    return np.ascontiguousarray(np.column_stack([2*Q[1]-1,np.clip(Q[0],-3.,3.)]))

def normalize(X,V):
    mu=X.mean(0) if len(X) else np.zeros(X.shape[1])
    sd=np.maximum(X.std(0),.15) if len(X) else np.ones(X.shape[1])
    return np.clip((X-mu)/sd,-3.,3.),np.clip((V-mu)/sd,-3.,3.)

def features(U,W,terms):
    A=np.ones((len(U),1+len(terms)));B=np.ones((len(W),1+len(terms)))
    for j,(a,b) in enumerate(terms,1):
        x=U[:,a] if b<0 else U[:,a]*U[:,b]
        v=W[:,a] if b<0 else W[:,a]*W[:,b]
        # Center every local term; scaling for quadratic terms.
        mu=float(x.mean()) if len(x) else 0.
        sd=max(float(x.std()),.25) if len(x) else 1.
        A[:,j]=np.clip((x-mu)/sd,-4.,4.);B[:,j]=np.clip((v-mu)/sd,-4.,4.)
    return A,B

def choose_terms(U,r,d):
    if len(U)<24:return [],[]
    v=U-U.mean(0)
    h=v.T@r;score=h*h/(np.sum(v*v,axis=0)+4.)
    z=U*U;z-=z.mean(0);h=z.T@r
    quad=h*h/(np.sum(z*z,axis=0)+4.)
    def distinct(scores,k):
        ids=[];seen=set()
        for a in np.argsort(-scores,kind='stable'):
            if int(a)%d in seen:continue
            ids.append(int(a));seen.add(int(a)%d)
            if len(ids)==k:break
        return ids
    affine=[(a,-1) for a in distinct(score,min(3,d))]
    pool=distinct(np.maximum(score,quad),min(5,d))
    nonlinear=[(a,b) for i,a in enumerate(pool) for b in pool[i:]]
    x=np.column_stack([U[:,a]*U[:,b] for a,b in nonlinear])
    x-=x.mean(0);h=x.T@r
    sc=h*h/(np.sum(x*x,axis=0)+4.)
    extra=[nonlinear[j] for j in np.argsort(-sc,kind='stable')[:min(3,len(nonlinear))]] if len(U)>=48 else []
    return affine,extra

class Leaf:
    def __init__(self,train,query,ix,iy,r,d,terms=None,affine=None):
        self.ix=ix;self.iy=iy
        # Fit normalization only for columns used in the final design;
        # during search normalize full small feature bank once.
        if terms is None:
            U,W=normalize(train[ix],query[iy])
            a,b=choose_terms(U,r[ix],d);self.terms=a+b;self.affine=1+len(a)
            self.A,self.V=features(U,W,self.terms)
        else:
            self.terms=[tuple(t) for t in terms];self.affine=affine
            U,W=normalize(train[ix],query[iy]);self.A,self.V=features(U,W,self.terms)
        self.D=self.A.T@self.A
        self.g=self.A.T@r[ix]
    def width(self,kind):
        return self.affine if kind=='affine' else self.A.shape[1]
    def recipe(self,kind):
        q=self.width(kind)
        return [list(t) for t in self.terms[:q-1]]

class DonorLinear:
    """Fixed selected validation donor, linear map on training
    residual. Use legacy max64 query and exact same cap/weights.
    Query once, then reuse for every changed residual."""
    def __init__(self,G,r,V,seed,rec):
        self.m=len(V);self.rec=rec
        if rec is None:return
        D=Donor(G,r,seed,rec['mode'],rec['axes'],(rec['k'],))
        Q=G.transform(V);U,self.inv=groups(G.space(rec['mode'],rec['axes'],(1.,)*len(rec['axes']),Q))
        ds,ix=M.query(D.tree,U,64);k=min(rec['k'],ds.shape[1])
        w=M.weights(ds,k);damp=np.minimum(1.,D.caps[rec['k']]/np.maximum(ds[:,k-1],1e-12))**2
        self.ix=ix[:,:k];self.w=w
        self.scale=rec['amp']*damp/(w.sum(1)+rec['lam'])
    def apply(self,r):
        if self.rec is None:return np.zeros(self.m)
        return ((self.w*r[self.ix]).sum(1)*self.scale)[self.inv]

class Field:
    def __init__(self,G,V,r,splits):
        self.train=coordinates((G.raw,G.rank));self.val=coordinates(G.transform(V))
        self.splits=splits;self.d=G.d
        self.a=partition(G.rank,splits);self.b=partition(G.transform(V)[1],splits)
        self.r=r;self.cache={}
    def leaf(self,j):
        if j not in self.cache:
            self.cache[j]=Leaf(self.train,self.val,self.a[j],self.b[j],self.r,self.d)
        return self.cache[j]
    def screen(self,e,donor,levels=(16,64,256),kinds=('affine','rich'),lams=(4.,32.)):
        # Fixed-parent cheap candidate scores. Only selected
        # finalists need global cross moments and exact joint solve.
        rows=[]
        counts=sorted(set(min(len(self.splits),k-1) for k in levels))
        for n in counts:
            ids=leaves(self.splits[:n]);ls=[self.leaf(j) for j in ids]
            for kind in kinds:
                for lam in lams:
                    a=np.zeros(len(self.r));b=np.zeros(len(e))
                    for L in ls:
                        q=L.width(kind);D=L.D[:q,:q]+lam*np.eye(q);z=np.linalg.solve(D,L.g[:q])
                        a[L.ix]=L.A[:,:q]@z;b[L.iy]=L.V[:,:q]@z
                    delta=b-donor.apply(a)
                    rows.append((E.gain(delta,e),n,kind,lam))
        rows.sort(key=lambda x:-x[0]);return rows
    def recipe(self,n,kind,lam):
        return dict(splits=self.splits[:n],terms=[(j,self.leaf(j).recipe(kind)) for j in leaves(self.splits[:n])],lam=lam,kind=kind,leaves=n+1)
    def blocks(self,n,kind):
        return [self.leaf(j) for j in leaves(self.splits[:n])]
