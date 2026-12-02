"""Progressive h/p refinement: do not generate finer leaf bases
unless coarse validation predicts useful additional resolution.
Share pilot tree state, node moments, donor geometry, and
Schur updates across candidates. Heuristic structural stopping;
each retained joint solution is algebraically exact."""
import heapq
import numpy as np
from scipy.linalg import cholesky,cho_solve,solve_triangular
from . import region as R
from . import field as F,field_core as P
from . import basis as E
from . import model as Base

class TreeBuilder:
    def __init__(self,G,r,seed):
        self.G=G;self.r=np.ascontiguousarray(r);self.Z=np.ascontiguousarray(2*G.rank-1)
        self.I=np.ascontiguousarray(np.minimum((G.rank*F.BINS).astype(np.int32),F.BINS-1),np.uint8)
        ix=np.sort(np.random.default_rng(seed+11300).choice(G.n,min(8192,G.n),replace=False)).astype(np.int32)
        self.pilot=len(ix);self.noise=float(np.mean(r*r));self.scanned=0
        self.heap=[];self.splits=[];self.nodes=[(ix,self.hist(ix))]
        self.push(0)
    def hist(self,ix):
        G=self.G;H=np.zeros((G.d,F.BINS,2+3*G.d))
        ix=np.ascontiguousarray(ix,np.int32);R.lib.hist(G.n,G.d,F.BINS,len(ix),ix,self.I,self.Z,self.r,H)
        self.scanned+=len(ix);return H
    def push(self,a):
        z=R.candidate(self.nodes[a][1],16,self.noise)
        if z:heapq.heappush(self.heap,(-z[0],a,z[1],z[2]))
    def grow(self,n):
        while self.heap and len(self.splits)<n-1:
            _,a,j,k=heapq.heappop(self.heap);ix,H=self.nodes[a];ok=self.I[ix,j]<k
            l,r=ix[ok],ix[~ok]
            if len(l)<=len(r):hl=self.hist(l);hr=H-hl
            else:hr=self.hist(r);hl=H-hr
            b=len(self.nodes);c=b+1
            self.nodes.extend(((l,hl),(r,hr)));self.splits.append((a,j,k,b,c));self.push(b);self.push(c)
            self.nodes[a]=None
        return self.splits

class Bank(F.Field):
    def __init__(self,G,V,r):
        super().__init__(G,V,r,[])
        self.X=G.rank;self.V=G.transform(V)[1]
    def grow(self,splits):
        for a,j,k,l,h in splits[len(self.splits):]:
            for X,nodes in ((self.X,self.a),(self.V,self.b)):
                ix=nodes[a];ok=X[ix,j]*F.BINS<k;nodes[l]=ix[ok];nodes[h]=ix[~ok]
        self.splits=list(splits)

class IncrementalCore(P.Core):
    def __init__(self,*a):
        super().__init__(*a);self.factors={};self.schur={};self.update_counts=[]
    def leaf_factor(self,L,kind,lam):
        key=(id(L),kind,lam)
        if key not in self.factors:
            q=L.width(kind);B=self.block(L)[:,:q]
            C=cholesky(L.D[:q,:q]+lam*np.eye(q),lower=True,check_finite=False)
            h=L.A[:,:q].T@self.r[L.ix]
            W=solve_triangular(C,B.T,lower=True,check_finite=False)
            u=solve_triangular(C,h,lower=True,check_finite=False)
            self.factors[key]=(L,B,C,h,W,u)
        return key
    def solve(self,ls,kind,lam):
        keys=[self.leaf_factor(L,kind,lam) for L in ls];ks=set(keys);cfg=(kind,lam)
        if cfg in self.schur:
            old,S,b=self.schur[cfg];S=S.copy();b=b.copy()
        else:old=set();S=self.H.copy();b=np.zeros(len(S))
        removed=old-ks;added=ks-old
        def update(keylist,sign):
            if not keylist:return
            # Stable order independent of object ids: use prior
            # leaf row minimum and width, insertion order.
            wanted=set(keylist)
            blocks=[x for k,x in self.factors.items() if k in wanted]
            W=np.vstack([x[4] for x in blocks]);u=np.concatenate([x[5] for x in blocks])
            S[:]+=sign*(W.T@W);b[:]+=sign*(W.T@u)
        update(removed,+1);update(added,-1)
        self.schur[cfg]=(ks,S,b);self.update_counts.append([len(removed),len(added),len(ks&old)])
        dc=cho_solve((cholesky(S,lower=True,check_finite=False),True),b,check_finite=False)
        dr=P.mv(self.A,self.P@dc);dp=P.mv(self.V,self.P@dc)
        for key in keys:
            L,B,C,h,_,_=self.factors[key];q=len(h)
            z=cho_solve((C,True),h-B.T@dc,check_finite=False)
            dr[L.ix]+=L.A[:,:q]@z;dp[L.iy]+=L.V[:,:q]@z
        return self.r-dr,self.pred+dp

def select(G,y,V,v,rec,p,r,seed,donor_rec,donor_pred,linear,maximum=256,force=False):
    if G.d>32 or G.n<256:return None,p,r,dict(skipped='size')
    e=v-p-donor_pred;mse=float(np.mean(e*e))
    tree=TreeBuilder(G,r,seed);bank=Bank(G,V,r);allrows=[];stages=[]
    prev=-np.inf
    for n in (16,64,256):
        if n>maximum:break
        old=len(tree.splits);splits=tree.grow(n)
        if len(splits)==old and allrows:break
        if len(splits)<3:return None,p,r,dict(skipped='no tree')
        bank.grow(splits)
        rows=bank.screen(e,linear,levels=(n,))
        allrows.extend(rows);best=rows[0][0];stages.append([len(splits)+1,best])
        if not force:
            if best<=.001*mse:break
            if n>16 and best<=prev+.001*mse:break
        prev=max(prev,best)
        if len(splits)<n-1:break
    allrows.sort(key=lambda x:-x[0]);short=[];seen=set()
    for row in allrows:
        score,n,k,l=row
        if score<=0:break
        if (n,k) not in seen:short.append(row);seen.add((n,k))
        if len(short)==2:break
    st=dict(stages=stages,pilot=tree.pilot,scanned_rows=tree.scanned,built_leaves=len(bank.cache),tree_leaves=len(tree.splits)+1,screened=[list(x) for x in allrows],selected=0)
    if not short:return None,p,r,st
    core=IncrementalCore(G,y,V,rec)
    np.testing.assert_allclose(core.pred,p,atol=1e-8,rtol=1e-9)
    best=(0.,None,p,r);logs=[]
    for _,n,k,l in short:
        rr,pp=core.solve(bank.blocks(n,k),k,l)
        d=pp-p+linear.apply(rr)-donor_pred
        score=E.gain(d,e);logs.append([score,n,k,l])
        if score>best[0]:best=(score,bank.recipe(n,k,l),pp,rr)
    st.update(joint=logs,updates=core.update_counts,selected=0 if best[1] is None else best[1]['leaves'])
    return best[1],best[2],best[3],st
def fit(G,y,V,rec,local):
    return P.fit(G,y,V,rec,local)
