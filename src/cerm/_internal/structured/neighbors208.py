"""Research switches for paired diagonal search and shared local moments."""
import ctypes as ct
import os
import numpy as np
from .kernels import native_function

P=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
I=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
N=ct.c_int


def _shape_ok(A,B):
    return (A.ndim==B.ndim==2 and 0<len(A)<2**30 and
            0<A.shape[1]<2**30 and B.shape[1]==A.shape[1] and
            len(B)<2**30)


def _query_ok(A,B,scale,k,eps,leaf):
    w=np.asarray(scale,dtype=float)
    return (_shape_ok(A,B) and w.shape==(A.shape[1],) and
            np.isfinite(w).all() and np.all(w>0) and
            np.all(w<=np.sqrt(np.finfo(float).max)) and
            1<=k<=len(A) and 1<=leaf<2**30 and np.isfinite(eps) and eps>=0)


def _counts_ok(ks,K):
    return (0<len(ks)<=8 and 3<=ks[0] and ks[-1]<=K<=64 and
            all(a<b for a,b in zip(ks,ks[1:])))


def shared_bank(A,B,r,dist,ix,ks):
    if os.environ.get("CERM_GRAM_208")!="1":
        return None
    if not (_shape_ok(A,B) and 1<=A.shape[1]<=32 and len(ks)>1 and
            ix.ndim==dist.ndim==2 and ix.shape==dist.shape and len(ix)==len(B)
            and _counts_ok(ks,ix.shape[1]) and ix.dtype.kind in "iu"
            and r.shape==(len(A),)):
        return None
    if ix.size and (ix.min()<0 or ix.max()>=len(A)):
        return None
    fn=native_function("neighbors208.cpp","shared_dots",[P,P,P,P,I,N,N,N,I,N,P,P])
    if fn is None:return None
    A,B,r,dist=(np.ascontiguousarray(x,dtype=float) for x in (A,B,r,dist))
    ix=np.ascontiguousarray(ix,dtype=np.int64);ks=np.ascontiguousarray(ks,dtype=np.int64)
    n,K=ix.shape
    mean=np.empty((len(ks),n));linear=np.empty_like(mean)
    fn(A,B,r,dist,ix,n,K,A.shape[1],ks,len(ks),mean,linear)
    return mean,linear


def dual_query(A,B,scale,k,eps=0.,leaf=32):
    if not _query_ok(A,B,scale,k,eps,leaf):return None
    fn=native_function("neighbors208.cpp","dual_query",[P,P,P,N,N,N,N,N,ct.c_double,P,I,I])
    if fn is None:return None
    A,B=(np.ascontiguousarray(x,dtype=float) for x in (A,B))
    w=np.ascontiguousarray(np.asarray(scale,dtype=float)**2)
    n,d=A.shape;m=len(B)
    ds=np.empty((2,m,k));ix=np.empty((2,m,k),dtype=np.int64)
    diag=np.zeros(4,dtype=np.int64)
    fn(A,B,w,n,m,d,k,leaf,eps,ds,ix,diag)
    return [(ds[j],ix[j]) for j in range(2)],diag


def triple_query(A,B,scale,E,F,k,eps=0.,leaf=32):
    if not (_query_ok(A,B,scale,k,eps,leaf) and E.ndim==F.ndim==2
            and E.shape[0]==len(A) and F.shape==(len(B),E.shape[1])
            and E.shape[1]>0):
        return None
    fn=native_function("neighbors208.cpp","triple_query",
                       [P,P,P,P,P,N,N,N,N,N,N,ct.c_double,P,I,I])
    if fn is None:return None
    A,B,E,F=(np.ascontiguousarray(x,dtype=float) for x in (A,B,E,F))
    w=np.ascontiguousarray(np.asarray(scale,dtype=float)**2)
    n,d=A.shape;m=len(B);e=E.shape[1]
    ds=np.empty((3,m,k));ix=np.empty((3,m,k),dtype=np.int64)
    diag=np.zeros(5,dtype=np.int64)
    fn(A,B,w,E,F,n,m,d,e,k,leaf,eps,ds,ix,diag)
    return [(ds[j],ix[j]) for j in range(3)],diag


def query_family(geos,scales,k,eps):
    """Reuse one donor partition for each diagonal family.

    With eps>0, each metric has its own approximate-neighbor guarantee,
    but neither its ordering nor tie choice must match SciPy.
    """
    mode=os.environ.get("CERM_METRIC_208","off")
    if mode not in ("triple","exact"):
        return {},{}
    all_views={key:(A,B) for key,A,B in geos}
    out={};stats={}
    for key in ("raw","rank"):
        A,B=all_views[(key,)]
        if len(A)<256 or len(B)<64 or A.shape[1]<3:
            continue
        tolerance=0. if mode=="exact" else eps
        learned=all_views.get(("learned",))
        d=A.shape[1]
        if key=="raw" and mode in ("triple","exact") and learned is not None and learned[0].shape[1]>d:
            E,F=learned[0][:,d:],learned[1][:,d:]
            result=triple_query(A,B,scales[key],E,F,k,tolerance)
            keys=[(key,),(key,"variogram"),("learned",)]
        else:
            result=dual_query(A,B,scales[key],k,tolerance)
            keys=[(key,),(key,"variogram")]
        if result is not None:
            values,diag=result
            out.update(zip(keys,values))
            stats[key]={"queries":len(B),"d":d,"scan_count":int(diag[0]),
                        "shared_count":int(diag[1]),"node_visits":int(diag[2]),
                        "nodes":int(diag[3])}
            if len(diag)>4:stats[key]["separate_leaf_scans"]=int(diag[4])
    return out,stats


def family_bank(A,B,scale,V,W,L,M,r,ks,eps,leaf=32):
    """Fused query and local bank for the supported two/three metrics."""
    if not (_shape_ok(A,B) and _counts_ok(ks,min(len(A),64)) and
            _query_ok(A,B,scale,ks[-1],eps,leaf)):
        return None
    d=A.shape[1];n=len(A);m=len(B)
    if not (3<=d<=32 and V.shape==A.shape and W.shape==B.shape
            and r.shape==(n,)):
        return None
    if L is None:
        e=0;L=M=E=F=np.empty(0)
    else:
        if not (L.ndim==M.ndim==2 and L.shape[0]==n
                and M.shape==(m,L.shape[1])):
            return None
        if L.shape[1]<=d:
            e=0;L=M=E=F=np.empty(0)
        elif L.shape[1]>32:return None
        else:
            e=L.shape[1]-d;E=L[:,d:];F=M[:,d:]
    fn=native_function("neighbors208.cpp","family_bank",
                       [P,P,P,P,P,P,P,P,P,P,N,N,N,N,N,N,ct.c_double,I,N,P,P,I])
    if fn is None:return None
    A,B,V,W,L,M,E,F,r=(np.ascontiguousarray(x,dtype=float) for x in (A,B,V,W,L,M,E,F,r))
    weights=np.ascontiguousarray(np.asarray(scale,dtype=float)**2)
    ks=np.ascontiguousarray(ks,dtype=np.int64)
    count=3 if e else 2
    mu=np.empty((count,len(ks),m));lin=np.empty_like(mu);diag=np.zeros(5,dtype=np.int64)
    fn(A,B,weights,V,W,L,M,E,F,r,n,m,d,e,int(ks[-1]),leaf,eps,ks,len(ks),mu,lin,diag)
    cap=3*max(float(r.std()),1e-12)
    out=[]
    for a,b in zip(mu,lin):
        pred={}
        for j,k in enumerate(ks.tolist()):
            pred[(k,"mean")]=np.clip(a[j],-cap,cap)
            pred[(k,"linear")]=np.clip(b[j],-cap,cap)
        out.append(pred)
    return out,diag


def predict_family(geos,scales,r,eps):
    if os.environ.get("CERM_METRIC_208")!="fused":return {},{}
    all_views={key:(A,B) for key,A,B in geos}
    out={};stats={};ks=sorted(set(min(k,len(r)) for k in (8,16,32,64)))
    for key in ("raw","rank"):
        A,B=all_views[(key,)]
        if len(A)<256 or len(B)<64 or A.shape[1]<3:continue
        V,W=all_views[(key,"variogram")]
        L,M=all_views[("learned",)] if key=="raw" else (None,None)
        if L is not None and L.shape[1]>32:L=M=None
        result=family_bank(A,B,scales[key],V,W,L,M,r,ks,eps)
        if result is None:continue
        pred,diag=result
        keys=[(key,),(key,"variogram")]
        if len(pred)==3:keys.append(("learned",))
        out.update(zip(keys,pred))
        stats[key]={"queries":len(B),"d":A.shape[1],"scan_count":int(diag[0]),
                    "shared_count":int(diag[1]),"node_visits":int(diag[2]),"nodes":int(diag[3]),
                    "separate_leaf_scans":int(diag[4]),"fused":True}
    return out,stats
