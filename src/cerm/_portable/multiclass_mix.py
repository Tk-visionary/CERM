"""Data-only Stage227 probability mixture. No fitting or native dependencies."""
import numpy as np
from scipy.special import softmax
from .primitives import base_u
from .validation import array,exact_keys,require,recipe,number,positive,vec

def posterior_numpy(d,y,k):
    # Use identical float32 distances and deterministic index ties as the C++ heap.
    d=np.asarray(d,dtype=np.float32)
    y=np.asarray(y,dtype=np.int32)
    out=np.empty((len(d),4,k))
    for i,row in enumerate(d):
        order=np.argsort(row,kind="stable")[:32]
        ds=row[order].astype(float)
        labels=y[order]
        for s,l in enumerate((4,8,32)):
            l=min(l,len(ds));bw=max(ds[l-1],1e-12)
            w=np.exp(-2*(ds[:l]-ds[0])/bw)
            v=np.bincount(labels[:l],weights=w,minlength=k)
            out[i,s]=(v+.005)/(w.sum()+.005*k)
        v=np.full(k,np.inf)
        np.minimum.at(v,y,row)
        w=np.exp(-4*(v-ds[0])/max(ds[min(7,len(ds)-1)],1e-12))
        out[i,3]=(w+.001)/(w.sum()+.001*k)
    return out

def gate_features(p,q):
    conflict=np.clip(.5*abs(p-q).sum(1)/.6,0,1)
    reliable=np.clip((q.max(1)-.35)/.55,0,1)
    over=np.clip((p.max(1)-.55)/.4,0,1)
    return np.column_stack([a*b*c for a in (1-conflict,conflict)
                            for b in (1-reliable,reliable) for c in (1-over,over)])

def sharp(q,t):
    return softmax(t*np.log(np.maximum(q,1e-12)),axis=1)

def local_experts(C,state,posterior=posterior_numpy):
    y=np.asarray(state["labels"],dtype=np.int32);k=len(np.unique(y))
    raw=[];metric=[]
    for desc,R,P in state["views"]:
        R=np.ascontiguousarray(R,dtype=np.float32)
        P=np.ascontiguousarray(P,dtype=np.float32)
        d=R.shape[1]
        Z=np.column_stack([base_u(C,q) for q in desc])
        V=np.ascontiguousarray(Z[:,:d],dtype=np.float32)
        W=np.ascontiguousarray(Z[:,d:],dtype=np.float32)
        rn=(R*R).sum(1);pn=(P*P).sum(1)
        rr=[];mm=[]
        # Bound temporary distance workspaces to <= 2^20 entries per matrix.
        step=max(1,min(256,1048576//len(y)))
        for a in range(0,len(Z),step):
            v=V[a:a+step];w=W[a:a+step]
            Dr=np.maximum((v*v).sum(1)[:,None]+rn-2*v@R.T,0.)
            Dp=np.maximum((w*w).sum(1)[:,None]+pn-2*w@P.T,0.)
            rr.append(posterior(Dr,y,k));mm.append(posterior(Dr+Dp,y,k))
        raw.append(np.concatenate(rr));metric.append(np.concatenate(mm))
    Q=(np.mean(raw,axis=0),np.mean(metric,axis=0))
    return [Q[j][:,i] for j in (0,1) for i in (0,1,2,3)]

def experts(p,qs,scales):
    return [sharp(z,t) for z,t in zip(qs,scales)]+[sharp(p,.75),sharp(p,1.25)]

def mix(p,qs,gate):
    Q=np.stack(qs,axis=1)
    G=gate_features(p,Q.mean(1))
    w=np.maximum(G@gate,0.)
    w/=np.maximum(1.,w.sum(1,keepdims=True)/.8)
    return p*(1-w.sum(1,keepdims=True))+np.einsum("ne,nek->nk",w,Q)

def predict(p,C,state,posterior=posterior_numpy):
    qs=local_experts(C,state,posterior)
    return mix(p,experts(p,qs,state["scales"]),state["gate"])

def validate(state,d,k):
    exact_keys(state,"labels views scales gate")
    y=array(state["labels"],1)
    require(y.dtype.kind in "iu" and k<=32 and k>=3 and 1<=len(y)<=32768 and
            np.array_equal(np.unique(y),np.arange(k)),"invalid mixture donor labels")
    require(len(state["views"])==2,"invalid mixture metric count")
    for desc,R,P in state["views"]:
        R=array(R,2);P=array(P,2)
        require(R.shape==(len(y),d) and P.shape==(len(y),min(k-1,8,d)) and
                len(desc)==d+P.shape[1],"invalid mixture metric shape")
        require(np.all(abs(R)<=3.) and np.all(abs(P)<=3.),"invalid donor coordinate")
        for rec,mu,sd in desc:
            recipe(rec,d);number(mu);positive(sd)
    s=vec(state["scales"],8,True)
    require(np.all((s>=.7)&(s<=2.5)),"invalid mixture temperature")
    g=array(state["gate"],2)
    require(g.shape==(8,10) and np.all(g>=0) and np.all(g.sum(1)<=.80000001),
            "invalid mixture gate")
