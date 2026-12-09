"""Optional native kernels for the experimental multiclass mixture."""
import ctypes as ct
import numpy as np
from scipy.special import softmax, logsumexp
from .kernels import native_function

D=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
F=np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
I=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
N=ct.c_int

def hvp(q,p):
    q=np.ascontiguousarray(q,dtype=np.float64)
    p=np.ascontiguousarray(p,dtype=np.float64)
    fn=native_function("multiclass227.cpp","hvp_rows",[D,D,N,N])
    if fn is None:return p*(q-np.sum(p*q,axis=1,keepdims=True))
    fn(q,p,*p.shape)
    return q

def hvpf(q,p):
    q=np.ascontiguousarray(q,dtype=np.float32)
    p=np.ascontiguousarray(p,dtype=np.float32)
    fn=native_function("multiclass227.cpp","hvp_rows_f",[F,F,N,N])
    if fn is None:return p*(q-np.sum(p*q,axis=1,keepdims=True))
    fn(q,p,*p.shape)
    return q

def terms(f,y):
    f=np.ascontiguousarray(f,dtype=np.float64)
    y=np.ascontiguousarray(y,dtype=np.float64)
    fn=native_function("multiclass227.cpp","softmax_rows",[D,D,D,D,N,N],ct.c_double)
    if fn is None:
        p=softmax(f,axis=1)
        return float(np.sum(logsumexp(f,axis=1)-np.sum(f*y,axis=1))),p-y,p
    p=np.empty_like(f);r=np.empty_like(f)
    v=fn(f,y,p,r,*f.shape)
    return v,r,p

def posterior(d,y,k):
    from ..._portable.multiclass_mix import posterior_numpy
    d=np.ascontiguousarray(d,dtype=np.float32)
    y=np.ascontiguousarray(y,dtype=np.int32)
    fn=native_function("multiclass227.cpp","multi_post",[F,I,D,N,N,N])
    if fn is None:return posterior_numpy(d,y,k)
    out=np.empty((len(d),4,k));fn(d,y,out,len(d),d.shape[1],k)
    return out
