"""Working additional loss and shared-output estimators, private engine."""
import os
import numpy as np
from .shared_basis import SharedBasis
from .losses import (
    QuantileLoss, MultiSquaredLoss, HuberLoss, TweedieLoss,
    SoftmaxLoss, IndependentLogisticLoss,
)
from .generalized_head import fit_head, fit_quantile


class ReferenceHeads:
    def __init__(self, loss, seed, quantiles=None, non_crossing="cumulative_max"):
        self.loss = loss
        self.seed = seed
        self.quantiles = quantiles
        self.non_crossing = non_crossing

    def fit(self, X, y, sample_weight=None):
        # For log-link regression use log1p counts/amounts as a
        # representation surrogate; the actual head fits the original y.
        signal = np.log1p(y) if isinstance(self.loss,TweedieLoss) else y
        basis = None
        basis_diag = {}
        if (os.environ.get("CERM_BASIS_209")=="guarded" and
                sample_weight is None and self.quantiles is None):
            from .guarded_basis import guarded_enrichment
            basis,basis_diag=guarded_enrichment(X,y,self.loss,self.seed)
        self.basis = SharedBasis(self.seed) if basis is None else basis
        A = self.basis.fit_transform(X,signal,sample_weight) if basis is None else basis.transform(X)
        pen = np.full(A.shape[1],.5);pen[0]=1e-6
        if self.quantiles is not None:
            G = A.T@A
            pairs = [fit_quantile(A,y,pen,t,gram=G,sample_weight=sample_weight) for t in self.quantiles]
            self.beta = np.column_stack([b for b,_ in pairs])
            self.diagnostics = dict(solver="pinball_admm", heads=[d for _,d in pairs],
                                    converged=all(d["converged"] for _,d in pairs))
        else:
            self.beta,self.diagnostics = fit_head(self.loss,A,y,pen,sample_weight)
        self.diagnostics.update(basis_diag)
        self.diagnostics["basis_width"] = self.basis.width_
        self.diagnostics["weighted"] = sample_weight is not None
        return self

    def raw(self,X):
        return self.basis.transform(X)@self.beta

    def predict(self,X):
        f = self.raw(X)
        if self.quantiles is not None:
            return np.maximum.accumulate(f,axis=1) if self.non_crossing=="cumulative_max" else f
        return self.loss.response(f)
