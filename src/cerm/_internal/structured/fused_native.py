"""Optional C++17 fused memory-bound kernels; retain original reference paths."""
import ctypes as ct
import os

import numpy as np

from .kernels import native_function

P=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
F=np.ctypeslib.ndpointer(dtype=np.float64,flags="F_CONTIGUOUS")
I=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
J=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
N=ct.c_int
KINDS={"one":0,"raw":1,"rank":2,"hinge":3,"rawhinge":4,"quad":5,"rawquad":6}


def function(name,args):
    if os.environ.get("CERM_FUSED_CPP")!="1":
        return None
    return native_function("fused.cpp",name,args)


def encode(recs):
    data=[];cuts=[];other=[]
    for j,r in enumerate(recs):
        k=KINDS.get(r[0])
        if k is None:
            other.append((j,r));continue
        data.append((k,r[1] if k else 0,r[2] if k in (5,6) else 0,j))
        cuts.append(r[2] if k in (3,4) else 0.)
    return np.asarray(data,dtype=np.int32).reshape(-1,4),np.asarray(cuts,dtype=float),other


def primitive_matrix(C,recs,eval_rec):
    if len(recs)<32:
        return None
    fn=function("primitive_matrix",[P,P,P,I,P,N,N,N,N,P])
    if fn is None:
        return None
    rec,cut,other=encode(recs)
    R,Q,U=(np.ascontiguousarray(z,dtype=float) for z in C[:3])
    out=np.empty((len(R),len(recs)))
    fn(R,Q,U,rec,cut,len(R),R.shape[1],len(rec),len(recs),out)
    for j,r in other:
        out[:,j]=eval_rec(C,r)
    return out


def recipe_split(C,res,recs,candidates):
    if len(recs)<32:
        return None
    fn=function("recipe_split",[P,P,P,P,I,P,P,I,N,N,N,P,P,P,P])
    if fn is None:
        return None
    rec,threshold,other=encode(recs)
    if other:
        return None
    R,Q,U=(np.ascontiguousarray(z,dtype=float) for z in C[:3])
    n,d=R.shape;p=len(rec)
    axes=np.asarray([j for j,_ in candidates],dtype=np.int32)
    cuts=np.asarray([z for _,z in candidates],dtype=float)
    if np.any(np.diff(axes)<0):
        return None
    offsets=np.r_[0,np.cumsum(np.bincount(axes,minlength=d))].astype(np.int32)
    L=np.empty((len(cuts),p));V=np.empty_like(L)
    h=np.zeros(p);v=np.zeros(p)
    fn(R,Q,U,np.ascontiguousarray(res,dtype=float),rec,threshold,cuts,offsets,n,d,p,L,V,h,v)
    return L,V,h,v


def weighted_design(A,w):
    if A.size<16384 or not A.flags.c_contiguous:
        return None
    fn=function("weighted_transpose",[P,P,N,N,F])
    if fn is None:
        return None
    T=np.empty(A.shape,dtype=float,order="F")
    fn(A,np.sqrt(w),*A.shape,T)
    return T


def linear_bank(A,B,r,dist,ix,ks):
    if not (3<=A.shape[1]<=12 and ix.shape[1]<=64 and len(B)>=64):
        return None
    fn=function("linear_bank",[P,P,P,P,J,N,N,N,J,N,P,P])
    if fn is None:
        return None
    A,B,r,dist=(np.ascontiguousarray(x,dtype=float) for x in (A,B,r,dist))
    ix=np.ascontiguousarray(ix,dtype=np.int64);ks=np.ascontiguousarray(ks,dtype=np.int64)
    n,K=ix.shape
    mean=np.empty((len(ks),n));linear=np.empty_like(mean)
    fn(A,B,r,dist,ix,n,K,A.shape[1],ks,len(ks),mean,linear)
    return mean,linear


def axis_pairs(axes):
    return np.asarray([(a[0],a[1] if len(a)==2 else -1) for a in axes],dtype=np.int32).reshape(-1,2)


def hist_moments(U,r,w,k,axes):
    if len(axes)<4:
        return None
    fn=function("histogram_moments",[I,P,P,I,N,N,N,N,P,P])
    if fn is None:
        return None
    size=k**len(axes[0]);n=len(U)
    z=np.ascontiguousarray(np.minimum((np.clip(U,0.,1.)*k).astype(np.int32),k-1).T)
    g=np.zeros((len(axes),size));h=np.zeros_like(g)
    fn(z,np.ascontiguousarray(r),np.ascontiguousarray(w),axis_pairs(axes),n,k,len(axes),size,g,h)
    return g,h


def fold_scores(U,r,order):
    if U.shape[1]<4 or len(U)<128:
        return None
    fn=function("fold_moments",[I,P,I,N,N,N,N,N,P,P,P,P])
    if fn is None:
        return None
    n,d=U.shape;n0=(n+1)//2
    a=np.clip((U[order]+1.5)/3,0,1)
    r=np.ascontiguousarray(r[order])
    result=[]
    for axes,ks in [([(j,) for j in range(d)],(8,16,32)),
                    ([(i,j) for i in range(d) for j in range(i+1,d)],(5,9))]:
        ids=axis_pairs(axes)
        best=np.full(len(axes),-np.inf)
        for k in ks:
            z=np.ascontiguousarray(np.minimum((a*k).astype(np.int32),k-1).T)
            size=k**len(axes[0])
            # Bound moment scratch independently of the number of pairs.
            for lo in range(0,len(axes),128):
                hi=min(lo+128,len(axes));count=hi-lo
                g0=np.zeros((count,size));g1=np.zeros_like(g0)
                c0=np.zeros_like(g0);c1=np.zeros_like(g0)
                fn(z,r,ids[lo:hi],n,n0,k,count,size,g0,g1,c0,c1)
                p=g0/(c0+3.);q=g1/(c1+3.)
                total=np.sum(2*g1*p-c1*p*p,axis=1)+np.sum(2*g0*q-c0*q*q,axis=1)
                best[lo:hi]=np.maximum(best[lo:hi],total/n)
        result.extend(zip(best.tolist(),axes))
    return result
