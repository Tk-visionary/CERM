"""Shared fitted-distribution prediction interface (no training code)."""
import numpy as np
from .._internal.structured.residual_distribution import _levels


class DistributionInference:
    @staticmethod
    def _distribution_grid(thresholds,k):
        t = np.asarray(thresholds,dtype=float)
        if t.ndim<=1:
            return np.broadcast_to(_levels(t,"thresholds"),(k,max(1,t.size)))
        if t.ndim!=2 or t.shape[0]!=k or not t.shape[1] or not np.isfinite(t).all():
            raise ValueError("thresholds must be a finite shared grid or an output-by-grid matrix")
        return t

    def predict_residual_cdf(self, X, thresholds=None, *, offset=None, exposure=None):
        """Signed residual CDF; shape (n,G) or (n,K,G) for K outputs."""
        dist,g,f = self._distribution_inputs(X,offset,exposure)
        t = self.residual_thresholds_ if thresholds is None else thresholds
        if not hasattr(dist,"n_outputs"):
            return dist.cdf(g,_levels(t,"thresholds"))
        out = dist.cdf(g,self._distribution_grid(t,dist.n_outputs))
        return out[:,0,:] if f.ndim==1 else out

    def predict_survival(self, X, thresholds=None, *, offset=None, exposure=None):
        """Signed residual survival; one minus the residual CDF."""
        return 1.-self.predict_residual_cdf(X,thresholds,offset=offset,exposure=exposure)

    def predict_distribution(self, X, thresholds, *, offset=None, exposure=None):
        """Response marginal CDFs, on a shared or per-output grid."""
        dist,g,f = self._distribution_inputs(X,offset,exposure)
        if not hasattr(dist,"n_outputs"):
            t = _levels(thresholds,"thresholds")
            out = dist.cdf(g,t[None,:]-f[:,None])
            if self._distribution_nonnegative_:
                out[:,t<0] = 0.
            return out
        ff = f[:,None] if f.ndim==1 else f
        t = self._distribution_grid(thresholds,dist.n_outputs)
        out = dist.cdf(g,t[None,:,:]-ff[:,:,None])
        if self._distribution_nonnegative_:
            out = np.where(t[None,:,:]<0,0.,out)
        return out[:,0,:] if f.ndim==1 else out

    def predict_quantiles(self, X, quantiles=(0.1,0.5,0.9), *, offset=None, exposure=None):
        """Empirical response marginal quantiles, in requested level order."""
        dist,g,f = self._distribution_inputs(X,offset,exposure)
        if hasattr(dist,"n_outputs"):
            ff = f[:,None] if f.ndim==1 else f
            p = ff[:,:,None]+dist.quantiles(g,quantiles)
            if f.ndim==1:
                p = p[:,0,:]
        else:
            p = f[:,None]+dist.quantiles(g,quantiles)
        return np.maximum(p,0.) if self._distribution_nonnegative_ else p

    def predict_interval(self, X, coverage=0.9, *, simultaneous=False, test_weight=None,
                         offset=None, exposure=None):
        """Prediction intervals, shape (n,2) or (n,K,2).

        Default coverage is marginal for each output. simultaneous=True
        calibrates the maximum score across outputs, giving a joint
        rectangular prediction region. Importance mode requires positive
        per-query density ratios in test_weight (same units as calibration).
        Unattainable conformal ranks yield unbounded endpoints.
        """
        dist,g,f = self._distribution_inputs(X,offset,exposure)
        if hasattr(dist,"n_outputs"):
            ff = f[:,None] if f.ndim==1 else f
            p = ff[:,:,None]+dist.interval(g,coverage,simultaneous=simultaneous,
                                           test_weight=test_weight)
            if f.ndim==1:
                p = p[:,0,:]
        else:
            if test_weight is not None:
                raise ValueError("test_weight is only used with importance calibration")
            p = f[:,None]+dist.interval(g,coverage)
        return np.maximum(p,0.) if self._distribution_nonnegative_ else p
