"""Exact quadratic moment ledger for disjoint training-row partitions.

The ledger contains only moments of the frozen accepted dictionary,
never approximate candidate curvature or regularization. Each row
contributes exactly once to the final normal equations.
"""
import numpy as np
from numbers import Integral


class MomentLedger:
    def __init__(self,gram,rhs,rows):
        G=np.asarray(gram,dtype=float);H=np.asarray(rhs,dtype=float)
        if (G.ndim!=2 or G.shape[0]!=G.shape[1] or H.ndim!=2
                or H.shape[0]!=len(G) or not isinstance(rows,Integral) or rows<0):
            raise ValueError("invalid exact moment ledger")
        self.gram=G.copy();self.rhs=H.copy();self.rows=int(rows)

    def start(self,p,k):
        if self.gram.shape!=(p,p) or self.rhs.shape!=(p,k):
            raise ValueError("ledger dictionary/target mismatch")
        return self.gram.copy(),self.rhs.copy()


def complement_blocks(X,Y,indices,block=4096):
    """Yield only rows outside sorted pilot indices, in original order.

    O(n+m) mask/row work plus O((n/block) log m) boundary lookups.
    Scratch is bounded by a single block, with no full-size mask.
    """
    n=len(X)
    ids=np.asarray(indices)
    if (ids.ndim!=1 or not np.issubdtype(ids.dtype,np.integer) or
            len(ids)>n or np.any(ids<0) or np.any(ids>=n)
            or np.any(np.diff(ids)<=0) or block<1 or len(Y)!=n):
        raise ValueError("invalid pilot row partition")
    left=0
    for lo in range(0,n,block):
        hi=min(lo+block,n)
        right=int(np.searchsorted(ids,hi,side="left"))
        if right==left:
            yield X[lo:hi],Y[lo:hi]
        elif right-left<hi-lo:
            keep=np.ones(hi-lo,dtype=bool)
            keep[ids[left:right]-lo]=False
            yield X[lo:hi][keep],Y[lo:hi][keep]
        left=right
