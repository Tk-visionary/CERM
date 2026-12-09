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
        self.mixture = None
        basis = None
        basis_diag = {}
        if (isinstance(self.loss,SoftmaxLoss) and sample_weight is None and
                os.environ.get("CERM_MULTICLASS_227")=="1"):
            from .multiclass227 import fit
            selected,basis_diag=fit(X,y,self.seed)
            if selected is not None:
                self.basis,self.beta,self.mixture,self.diagnostics=selected
                return self
        mo_mode=os.environ.get("CERM_MULTIOUTPUT_211","off")
        if mo_mode not in ("profile","adaptive"):
            mo_mode="off"
        mo212=os.environ.get("CERM_MULTIOUTPUT_212","off")
        if mo212 in ("exact","log"):
            mo_mode="fast" if mo212=="exact" else "log"
        mo213=os.environ.get("CERM_MULTIOUTPUT_213","off")
        if mo213 not in ("shared","informative"):
            mo213="off"
        mo214=os.environ.get("CERM_MULTIOUTPUT_214","off")
        if mo214 in ("moment","compiled"):
            mo213=mo214
        mo215=os.environ.get("CERM_MULTIOUTPUT_215","off")
        if mo215 in ("moment","compiled"):
            mo213=mo215
        mo216=os.environ.get("CERM_MULTIOUTPUT_216","off")
        mo217=os.environ.get("CERM_MULTIOUTPUT_217","off")
        if mo217 not in ("multi","compact"):
            mo217="off"
        mo218=os.environ.get("CERM_MULTIOUTPUT_218","off")
        if mo218 in ("lean","balanced"):
            mo217=mo218
        if mo217 in ("multi","compact","lean","balanced"):
            mo216="auto"
        if mo216 in ("overlap","auto","fused"):
            mo215="moment";mo213="moment"
        if mo213 in ("shared","informative","moment","compiled"):
            mo_mode="log"
        mo=isinstance(self.loss,MultiSquaredLoss) and mo_mode in ("profile","adaptive","fast","log") and sample_weight is None
        if mo:
            from .multioutput_basis import fit_multioutput_profile, fit_logarithmic_multioutput
            solve=fit_logarithmic_multioutput if mo_mode.startswith("log") else fit_multioutput_profile
            if mo213 in ("shared","informative","moment","compiled"):
                selected,basis_diag=solve(X,y,self.seed,mo_mode,discovery=mo213,
                                          ledger=mo215 in ("moment","compiled"),
                                          matrixfree=mo216 if mo216 in ("overlap","auto","fused") else None,
                                          space=mo217 if mo217 in ("multi","compact","lean","balanced") else None)
            else:
                selected,basis_diag=solve(X,y,self.seed,mo_mode)
            if selected is not None:
                self.basis,self.beta,self.diagnostics=selected
                self.diagnostics.update(basis_diag,basis_width=self.basis.width_,weighted=False)
                return self
        mc_mode=os.environ.get("CERM_MULTICLASS_210","off")
        mc=isinstance(self.loss,SoftmaxLoss) and mc_mode in ("contrast","newton","adaptive")
        if mc and mc_mode=="adaptive" and sample_weight is None:
            from .multiclass_basis import fit_adaptive_multiclass
            selected,basis_diag=fit_adaptive_multiclass(X,y,self.seed)
            if selected is not None:
                self.basis,self.beta,self.diagnostics=selected
                self.diagnostics.update(basis_diag,basis_width=self.basis.width_,weighted=False)
                return self
        if (not mc and not mo and os.environ.get("CERM_BASIS_209")=="guarded" and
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
        elif mc and len(A)>=256 and y.shape[1]<=32:
            from .multiclass_head import fit_contrast_softmax, fit_newton_softmax
            solve=fit_contrast_softmax if mc_mode=="contrast" else fit_newton_softmax
            self.beta,self.diagnostics=solve(A,y,pen,w=sample_weight)
        else:
            self.beta,self.diagnostics = fit_head(self.loss,A,y,pen,sample_weight)
        self.diagnostics.update(basis_diag)
        self.diagnostics["basis_width"] = self.basis.width_
        self.diagnostics["weighted"] = sample_weight is not None
        return self

    def _mixture_probability(self,X):
        from .regional import localcoords
        from .native_multiclass227 import posterior
        from ..._portable.multiclass_mix import predict
        p=self.loss.response(self.basis.transform(X)@self.beta)
        return predict(p,localcoords(self.basis.grammar.coords(X)),self.mixture,posterior)

    def raw(self,X):
        if getattr(self,"mixture",None) is not None:
            return np.log(np.maximum(self._mixture_probability(X),1e-300))
        return self.basis.transform(X)@self.beta

    def predict(self,X):
        if getattr(self,"mixture",None) is not None:
            return self._mixture_probability(X)
        f = self.raw(X)
        if self.quantiles is not None:
            return np.maximum.accumulate(f,axis=1) if self.non_crossing=="cumulative_max" else f
        return self.loss.response(f)
