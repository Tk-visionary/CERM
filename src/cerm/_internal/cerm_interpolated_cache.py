"""Budgeted row-prefix CSR cache for untrusted tensor solver proposals.

Keep the original packed univariate basis for independent certification.
Only a bounded subset of rows is expanded, in bounded chunks. The remaining
rows are evaluated by the native local-support loops on contiguous views.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .cerm_interpolated_operator import PackedSplineBasis


class PartialCSRProposal:
    """Numeric matvec/adjoint/normal products with an optional row cache."""

    def __init__(self, operator, budget_bytes, *, chunk_bytes=256*1024):
        self.base = operator
        self.shape = operator.shape
        self.parts = operator.parts
        self.order = operator.order
        self.core = operator.core
        self.cache = None
        self.tail = None
        self.cached_rows = 0
        self.cache_bytes = 0
        if self.core is None or budget_bytes < 16:
            return
        from .cerm_interpolated_regression import _design_orders

        n,p = self.shape
        # Packed supports are canonical. Count the exact maximum number of
        # tensor entries, including products that might round to zero.
        counts = np.count_nonzero(operator.packed.indices>=0,axis=2)
        nnz = np.zeros(n,dtype=np.int64)
        for js in operator.combinations:
            nnz += np.prod(counts[:,js],axis=1,dtype=np.int64)
        # float64 values + int32 indices + int32 row pointers.
        prefix = np.cumsum(12*nnz+4,dtype=np.int64)
        rows = int(np.searchsorted(prefix,budget_bytes-4,side="right"))
        if not rows:
            return
        capacity = int(nnz[:rows].sum())
        if capacity>np.iinfo(np.int32).max:
            return
        data = np.empty(capacity,dtype=np.float64)
        indices = np.empty(capacity,dtype=np.int32)
        indptr = np.empty(rows+1,dtype=np.int32)
        indptr[0] = 0
        used = start = 0
        while start<rows:
            stop = min(rows,max(start+1,int(np.searchsorted(
                prefix,prefix[start]-12*nnz[start]-4+chunk_bytes,
                side="right"))))
            # The per-row tensor width is bounded by the original support
            # layout. Canonicalize copies of only this chunk.
            parts = [part[start:stop].copy() for part in operator.parts]
            for part in parts:
                part.sum_duplicates()
                part.eliminate_zeros()
                part.sort_indices()
            for block in _design_orders(parts,operator.order):
                pass
            block.eliminate_zeros()
            count = block.nnz
            if used+count>capacity:
                raise ValueError("partial CSR support capacity exceeded")
            data[used:used+count] = block.data
            indices[used:used+count] = block.indices
            indptr[start+1:stop+1] = block.indptr[1:]+used
            used += count
            start = stop
        self.cache = sparse.csr_matrix((data[:used],indices[:used],indptr),
                                       shape=(rows,p),copy=False)
        # Count allocated capacity, not just the exposed prefix of each
        # array. This is a retained-cache budget, not a peak-RSS promise.
        self.cache_bytes = data.nbytes+indices.nbytes+indptr.nbytes
        self.cached_rows = rows
        if rows<n:
            tail = object.__new__(PackedSplineBasis)
            tail.indices = operator.packed.indices[rows:]
            tail.values = operator.packed.values[rows:]
            tail.cards = operator.packed.cards
            self.tail = tail

    def matvec(self,vector):
        if self.cache is None:
            return self.base.matvec(vector)
        head = np.asarray(self.cache@vector).ravel()
        if self.tail is None:
            return head
        rest = self.core.interpolated_table_mv(
            self.tail,self.base.blocks,self.base.offsets,vector,False)
        return np.concatenate((head,rest))

    def rmatvec(self,vector):
        if self.cache is None:
            return self.base.rmatvec(vector)
        head = np.asarray(self.cache.T@vector[:self.cached_rows]).ravel()
        if self.tail is not None:
            head += self.core.interpolated_table_mv(
                self.tail,self.base.blocks,self.base.offsets,
                vector[self.cached_rows:],True)
        return head

    def normal_matvec(self,vector):
        if self.cache is None:
            return self.base.normal_matvec(vector)
        head = np.asarray(self.cache.T@(self.cache@vector)).ravel()
        if self.tail is not None:
            if self.core._interpolated_table_normal is not None:
                head += self.core.interpolated_table_normal(
                    self.tail,self.base.blocks,self.base.offsets,vector)
            else:
                tmp = self.core.interpolated_table_mv(
                    self.tail,self.base.blocks,self.base.offsets,vector,False)
                head += self.core.interpolated_table_mv(
                    self.tail,self.base.blocks,self.base.offsets,tmp,True)
        return head

    def gram_diagonal(self):
        # Construct the preconditioner from the original local supports.
        return self.base.gram_diagonal()


def make_partial_csr(operator,budget_bytes):
    try:
        return PartialCSRProposal(operator,budget_bytes)
    except (MemoryError,ValueError,OverflowError):
        return PartialCSRProposal(operator,0)
