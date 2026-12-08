import ctypes as C
from pathlib import Path
import numpy as np
from .solver import Partition
from .kernels import native_function
P=np.ctypeslib.ndpointer
ARGS=[P(dtype=np.float64,flags='C_CONTIGUOUS'),P(dtype=np.float64,flags='C_CONTIGUOUS'),*[C.c_int]*5,P(dtype=np.int32,flags='C_CONTIGUOUS'),P(dtype=np.int32,flags='C_CONTIGUOUS'),P(dtype=np.float64,flags='C_CONTIGUOUS')]
class FastPartition(Partition):
    def __init__(self,X,depth=6,min_leaf=24,residual=None):
        if residual is None or depth>20 or len(X)>2**31-1:
            super().__init__(X,depth,min_leaf,residual);return
        fn=native_function("tree.c","build_tree",ARGS,C.c_int)
        if fn is None:
            super().__init__(X,depth,min_leaf,residual);return
        X=np.ascontiguousarray(X,dtype=np.float64);r=np.ascontiguousarray(residual,dtype=np.float64)
        n,d=X.shape;cap=2**(depth+1)-1
        order=np.ascontiguousarray(np.argsort(X,axis=0,kind='stable').T,dtype=np.int32)
        axis=np.full(cap,-2,np.int32);cut=np.empty(cap)
        if fn(X,r,n,d,depth,min_leaf,cap,order,axis,cut):
            raise MemoryError("native tree workspace")
        self.children={};self.splits={}
        def visit(i):
            j=int(axis[i]);assert j>=-1
            self.children[i]=()
            if j>=0:
                a,b=2*i+1,2*i+2;self.children[i]=(a,b);self.splits[i]=(j,float(cut[i]));visit(a);visit(b)
        visit(0)
