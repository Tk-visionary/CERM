"""Experimental fixed-dictionary, nested-state dual-message CERM.
Not a replacement for the public estimator. All search uses compiled moments.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

def moments(F,y):
    return (F.T@F, F.T@y, float(y@y))

def add(a,b):
    return (a[0]+b[0],a[1]+b[1],a[2]+b[2])

def sym(a):
    return (a+a.T)*.5

def eliminate(train,val,idx,lam):
    H,h,c=train; V,v,e=val
    s=len(h)
    if len(idx)==0:
        return train,val,None
    I=np.asarray(idx,dtype=int)
    L=cho_factor(sym(H[np.ix_(I,I)])+lam*np.eye(len(I)),lower=True,check_finite=False)
    Z=cho_solve(L,np.column_stack([H[I,:],h[I]]),check_finite=False)
    P,q=-Z[:,:s],Z[:,s]
    C=V[:,I]; W=V[np.ix_(I,I)]
    CP=C@P
    tm=(sym(H+H[:,I]@P),h-H[:,I]@q,float(c-h[I]@q))
    vm=(sym(V+CP+CP.T+P.T@(W@P)),v-C@q+P.T@(v[I]-W@q),float(e-2*v[I]@q+q@W@q))
    return tm,vm,(I,P,q,cho_solve(L,np.eye(len(I)),check_finite=False))

class Messages:
    def __init__(self,children,train,val,active):
        self.children=children
        self.parent={}
        for i,ch in children.items():
            for j in ch:self.parent[j]=i
        self.train=train;self.val=val
        self.active=dict(active)
        self.msg={};self.updates=0
        self.rebuild()

    def rebuild(self):
        for i in sorted(self.children,reverse=True):self.refresh(i)

    def refresh(self,i):
        ch=self.children[i]
        if ch:
            a,b=(self.msg[j] for j in ch)
            tr,va=add(a[0],b[0]),add(a[1],b[1])
        else:
            tr,va=self.train[i],self.val[i]
        idx,lam=self.active.get(i,((),1.))
        self.msg[i]=eliminate(tr,va,idx,lam)
        self.updates+=1

    def change(self,i,choice):
        if choice is None:self.active.pop(i,None)
        else:self.active[i]=choice
        while True:
            self.refresh(i)
            if i==0:break
            i=self.parent[i]
        return self.loss

    @property
    def loss(self):
        return self.msg[0][1][2]

    @property
    def objective(self):
        return self.msg[0][0][2]

    def trial(self,i,choice):
        # Immutable old tuples; restore path exactly, no rollback roundoff.
        path=[i]
        while path[-1]!=0:path.append(self.parent[path[-1]])
        saved=[self.msg[j] for j in path]
        old=self.active.get(i)
        try:return self.change(i,choice)
        finally:
            if old is None:self.active.pop(i,None)
            else:self.active[i]=old
            for j,a in zip(path,saved):self.msg[j]=a

    def response(self,i,cache):
        """Mean and covariance response of outgoing state, outside validation only.
        Cache is valid until the next committed structural update."""
        if i in cache:return cache[i]
        s=len(self.msg[0][0][1])
        if i==0:
            z=np.zeros(s);S=np.zeros((s,s));g=np.zeros(s);T=np.zeros((s,s))
        else:
            j=self.parent[i]
            z,S,g,T=self.response(j,cache)
            sibling=next(k for k in self.children[j] if k!=i)
            V,v,_=self.msg[sibling][1]
            g=g+S@(v-V@z)
            T=T+S@V@S
        m=self.msg[i][2]
        if m is not None:
            I,P,q,Q=m
            z=z.copy();z[I]+=P@z+q
            g=g.copy();g[I]+=P@g
            def sandwich(W):
                R=W.copy();R[I,:]+=P@W
                R[:,I]+=R@P.T
                return sym(R)
            S=sandwich(S);S[np.ix_(I,I)]+=Q
            T=sandwich(T)
        cache[i]=(z,S,g,T)
        return cache[i]

    def frontier_loss(self,i,choice,raw,cache):
        """Exact new validation SSE, assuming no active terms in subtree i."""
        z,S,g,T=self.response(i,cache)
        H,h,_=raw[i]
        V,v,_=self.msg[i][1]
        I,lam=choice;I=np.asarray(I,dtype=int)
        C=H[:,I];D=S@C
        K=sym(H[np.ix_(I,I)]-C.T@D)+lam*np.eye(len(I))
        a=cho_solve(cho_factor(K,lower=True,check_finite=False),h[I]-C.T@z,check_finite=False)
        g=g+S@(v-V@z)
        cross=V[I,:]@D
        W=V[np.ix_(I,I)]-cross-cross.T+D.T@V@D+C.T@T@C
        l=v[I]-V[I,:]@z-C.T@g
        return float(self.loss-2*l@a+a@W@a)

    def coefficients(self):
        s=len(self.msg[0][0][1]);out={}
        def walk(i,z):
            z=z.copy();m=self.msg[i][2]
            if m is not None:
                I,P,q,_=m;z[I]+=P@z+q
            if self.children[i]:
                for j in self.children[i]:walk(j,z)
            else:out[i]=z
        walk(0,np.zeros(s));return out

class Dictionary:
    def __init__(self,X,y=None):
        self.lo,self.hi=np.quantile(X,[.01,.99],axis=0)
        self.scale=np.maximum(self.hi-self.lo,1e-12)
        self.knots=np.quantile(X,np.linspace(0,1,17),axis=0)
        self.d=X.shape[1]
        self.pairs=[]
        if y is not None and self.d>1:
            R,F=self.transform(X)
            H=F.T@F+.1*np.eye(F.shape[1]);b=F.T@y
            residual=y-F@np.linalg.solve(H,b)
            Q=2*R-1
            scores=[]
            for i in range(self.d):
                for j in range(i+1,self.d):
                    z=Q[:,i]*Q[:,j]
                    z-=z.mean()
                    scores.append((abs(z@residual)/(np.linalg.norm(z)+1e-12),i,j))
            self.pairs=[(i,j) for _,i,j in sorted(scores,reverse=True)[:4]]

    def transform(self,X):
        raw=np.clip((X-self.lo)/self.scale,-.5,1.5)
        rank=np.column_stack([np.interp(X[:,j],self.knots[:,j],np.linspace(0,1,17)) for j in range(self.d)])
        # fixed dictionary: intercept, raw slope, rank slope and 3 rank hinges
        F=np.column_stack([np.ones(len(X)),2*raw-1,2*rank-1,
                           *[np.maximum(rank-k,0.) for k in (.25,.5,.75)]])
        if self.pairs:
            Q=2*rank-1
            Z=[]
            for i,j in self.pairs:
                Z.extend([Q[:,i]*Q[:,j],Q[:,i]*np.abs(Q[:,j]),np.abs(Q[:,i])*Q[:,j],
                          np.abs(Q[:,i])*np.abs(Q[:,j])])
            F=np.column_stack([F,*Z])
        return rank,F

class Partition:
    def __init__(self,X,depth=6,min_leaf=24,residual=None):
        self.children={};self.splits={}
        def build(i,ix,lev):
            self.children[i]=()
            if lev==depth or len(ix)<2*min_leaf:return
            W=X[ix]
            candidates=[]
            for j in range(X.shape[1]):
                order=np.argsort(W[:,j],kind='stable');t=W[order,j]; n=len(t)
                cuts=np.flatnonzero(t[:-1]<t[1:])+1
                cuts=cuts[(cuts>=max(min_leaf,n//3))&(cuts<=min(n-min_leaf,2*n//3))]
                if not len(cuts):continue
                if residual is None:
                    k=cuts[np.argmin(np.abs(cuts-n/2))]
                    score=np.ptp(t)
                else:
                    rr=residual[ix[order]]; prefix=np.cumsum(rr)
                    z=prefix[cuts-1]-cuts*prefix[-1]/n
                    scores=z*z*n/(cuts*(n-cuts))
                    k=cuts[np.argmax(scores)];score=np.max(scores)
                split=t[k-1]+(t[k]-t[k-1])*.5
                candidates.append((score,j,split))
            if not candidates:return
            _,j,split=max(candidates)
            mask=W[:,j]<=split
            a,b=2*i+1,2*i+2
            self.children[i]=(a,b);self.splits[i]=(j,split)
            build(a,ix[mask],lev+1);build(b,ix[~mask],lev+1)
        build(0,np.arange(len(X)),0)

    def route(self,X):
        out={}
        def walk(i,ix):
            if not self.children[i]:out[i]=ix;return
            j,t=self.splits[i];a,b=self.children[i];ok=X[ix,j]<=t
            walk(a,ix[ok]);walk(b,ix[~ok])
        walk(0,np.arange(len(X)));return out

    def compile(self,X,F,y,V,Q,v,active):
        train={i:moments(F[ix],y[ix]) for i,ix in self.route(X).items()}
        val={i:moments(Q[ix],v[ix]) for i,ix in self.route(V).items()}
        return Messages(self.children,train,val,active)

class HSSRegressor:
    def __init__(self,depth=6,budget=20,random_state=0):
        self.depth=depth;self.budget=budget;self.random_state=random_state

    def fit(self,X,y):
        from sklearn.model_selection import train_test_split
        from time import perf_counter
        start=perf_counter()
        a,b=train_test_split(np.arange(len(X)),test_size=.2,random_state=self.random_state+97)
        self.center=float(np.mean(y[a]));self.scale=max(float(np.std(y[a])),1e-12)
        Y=(y-self.center)/self.scale
        self.dictionary=Dictionary(X[a],Y[a])
        R,F=self.dictionary.transform(X)
        s=F.shape[1];d=X.shape[1]
        G,h,_=moments(F[a],Y[a])
        initial=np.linalg.solve(G+.1*np.eye(s),h)
        self.tree=Partition(R[a],depth=self.depth,residual=Y[a]-F[a]@initial)
        root=(tuple(range(s)),.1)
        m=self.tree.compile(R[a],F[a],Y[a],R[b],F[b],Y[b],{0:root})
        compiled=perf_counter()
        # Two local families; fixed shortlist budget and deterministic order.
        # All candidates scored using only stored moments.
        # Build raw (uneliminated) node moments once, then rank the
        # candidate coordinates by their root-residual alignment.
        raw={}
        for i in sorted(self.tree.children,reverse=True):
            ch=self.tree.children[i]
            raw[i]=add(raw[ch[0]],raw[ch[1]]) if ch else m.train[i]
        local_choices={}
        for i,(H,h,_) in raw.items():
            score=np.abs(h-H@initial)/np.sqrt(np.diag(H)+1e-8)
            best=np.argsort(-score[1:])+1
            local_choices[i]=[(tuple([0]),2.),
                (tuple([0]+sorted(best[:4].tolist())),2.),
                (tuple([0]+sorted(best[:8].tolist())),5.)]
        frontier=list(self.tree.children[0]);history=[];trials=0
        rng=np.random.default_rng(self.random_state+981)
        for _ in range(self.budget):
            if not frontier:break
            pool=frontier if len(frontier)<=8 else sorted(rng.choice(frontier,8,replace=False))
            best=(m.loss,None,None)
            cache={}
            for i in pool:
                for choice in local_choices[i]:
                    loss=m.frontier_loss(i,choice,raw,cache);trials+=1
                    if loss<best[0]:best=(loss,i,choice)
            if best[1] is None or m.loss-best[0]<=max(1e-10,1e-4*m.loss):break
            i=best[1];m.change(i,best[2]);np.testing.assert_allclose(m.loss,best[0],atol=1e-7,rtol=1e-7);frontier.remove(i);frontier.extend(self.tree.children[i])
            history.append([int(i),len(best[2][0]),float(m.loss)])
        selected=perf_counter()
        # All fit rows refit; dictionary and topology remain inner-train fixed.
        final=self.tree.compile(R,F,Y,R[:0],F[:0],Y[:0],m.active)
        self.coef=final.coefficients()
        self.active=dict(m.active)
        self.diagnostics=dict(s=s,nodes=len(self.tree.children),trials=trials,accepted=len(history),
                              message_updates=m.updates,history=history,compile_s=compiled-start,
                              select_s=selected-compiled,refit_s=perf_counter()-selected)
        return self

    def predict(self,X):
        R,F=self.dictionary.transform(X);p=np.empty(len(X))
        for i,ix in self.tree.route(R).items():p[ix]=F[ix]@self.coef[i]
        return self.center+self.scale*p
