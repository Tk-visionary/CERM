"""Exact-in-real-arithmetic bounded CSR moment accumulation.
This accelerates dense SELECTED normal blocks, not a Gram-free solver.
Compilation is a setup cost, excluded from per-fit timing like imports.
"""
import ctypes as ct
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from .native import Library
lib=Library("moments.c")
I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
J=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.gram.argtypes=[ct.c_int64,ct.c_int32,J,I,D,D];lib.gram.restype=None
lib.cross.argtypes=[ct.c_int64,ct.c_int32,J,I,D,J,I,D,D];lib.cross.restype=None

def arrays(A):
 A=sp.csr_matrix(A)
 if not A.has_canonical_format:
  A=A.copy();A.sum_duplicates();A.sort_indices()
 if A.shape[1]>=2**31:raise ValueError('column cap')
 return A,np.ascontiguousarray(A.indptr,np.int64),np.ascontiguousarray(A.indices,np.int32),np.ascontiguousarray(A.data,np.float64)

def gram(A):
 A,p,i,v=arrays(A);out=np.zeros((A.shape[1],A.shape[1]))
 lib.gram(A.shape[0],A.shape[1],p,i,v,out);return out

def cross(A,B):
 A,ap,ai,av=arrays(A);B,bp,bi,bv=arrays(B)
 if len(ap)!=len(bp):raise ValueError('row mismatch')
 out=np.zeros((A.shape[1],B.shape[1]))
 lib.cross(A.shape[0],B.shape[1],ap,ai,av,bp,bi,bv,out);return out
