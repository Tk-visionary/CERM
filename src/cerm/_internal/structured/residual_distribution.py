"""Conditional empirical residual distributions and split conformal intervals.

The point predictor must already have been fitted on independent data.
The supplied calibration observations are split into a reference sample
for learning residual strata and a separate conformal calibration sample.
Only the latter determines the finite-sample interval inflation.
"""
import numpy as np


def _levels(values, name):
    a = np.asarray(values,dtype=float)
    if a.ndim == 0:
        a = a.reshape(1)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a nonempty finite scalar or 1D array")
    return a


class ResidualDistribution:
    def __init__(self, seed, conditional=True, calibration_fraction=.5):
        self.seed = seed
        self.conditional = conditional
        self.calibration_fraction = calibration_fraction

    def fit(self, A, f, y):
        n = len(y)
        frac = float(self.calibration_fraction)
        if not 0 < frac < 1:
            raise ValueError("calibration_fraction must lie in (0, 1)")
        m = int(np.ceil(n*frac))
        if m < 20 or n-m < 20:
            raise ValueError("Need at least 20 reference and 20 conformal calibration rows")
        rng = np.random.default_rng(self.seed+20191)
        a,b = np.split(rng.permutation(n),[n-m])
        r = y-f
        if not np.isfinite(r).all():
            raise ValueError("Residuals must be finite")
        rr = r[a]
        self.global_residuals = np.sort(rr)
        # Candidate axes include the point prediction, then the bounded
        # adapted coordinates, including axes discarded by the point
        # predictor. Reference data alone select bins.
        self.axis = -2  # no conditional split
        self.cuts = np.empty(0)
        self.signal = 0.
        self.groups = [self.global_residuals]
        # Heteroscedasticity and conditional location are both signals.
        # Normalize magnitudes for stability on differently scaled targets.
        ii = np.sort(rng.choice(len(a),min(len(a),1024),replace=False))
        pilot = a[ii]
        rp = r[pilot]
        unit = max(float(np.median(np.abs(rp))),1e-12)
        T = np.column_stack([rp/unit,np.log1p(np.abs(rp)/unit)])
        T = T-T.mean(axis=0)
        T /= np.maximum(T.std(axis=0),1e-12)
        # Conservative shrinkage and a minimum group size. This is a
        # simple supervised partition, not a consistent conditional CDF
        # estimator under arbitrary high-dimensional distributions.
        if self.conditional and len(pilot)>=48:
            nb = min(8,max(2,len(pilot)//48))
            for j in range(-1,A.shape[1]):
                z = f[pilot] if j==-1 else A[pilot,j]
                cuts = np.unique(np.quantile(z,np.arange(1,nb)/nb))
                cuts = cuts[(cuts>z.min())&(cuts<z.max())]
                if not len(cuts):
                    continue
                g = np.searchsorted(cuts,z,side="right")
                counts = np.bincount(g,minlength=len(cuts)+1)
                if counts.min()<12:
                    continue
                sums = np.column_stack([np.bincount(g,weights=T[:,k],minlength=len(counts))
                                        for k in range(T.shape[1])])
                gain = float(np.sum(sums*sums/counts[:,None])/len(pilot))
                # Penalize extra bins and multiple-axis search; reject
                # tiny explained variation. The conformal sample is untouched.
                gain -= (2.*len(cuts)+2.*np.log1p(A.shape[1]))/len(pilot)
                if gain > max(.04,self.signal):
                    zfull = f[a] if j==-1 else A[a,j]
                    gfull = np.searchsorted(cuts,zfull,side="right")
                    if np.bincount(gfull,minlength=len(counts)).min()<12:
                        continue
                    self.axis,self.cuts,self.signal = j,cuts,gain
                    self.groups = [np.sort(rr[gfull==i]) for i in range(len(counts))]
        self.mix = np.asarray([len(z)/(len(z)+16.) for z in self.groups])
        if self.axis==-2:
            self.mix[:] = 0.
        self.group_cdf = []
        G = self.global_residuals
        global_cdf = np.searchsorted(G,G,side="right")/len(G)
        for z,w in zip(self.groups,self.mix):
            local = np.searchsorted(z,G,side="right")/len(z)
            c = (1-w)*global_cdf+w*local
            c[-1] = 1.
            self.group_cdf.append(c)
        q = self._quantiles(np.array([.25,.75]))
        floor = max(.05*float(np.quantile(np.abs(rr),.75)),1e-12)
        self.scale = np.maximum((q[:,1]-q[:,0])/1.349,floor)
        # Calibration uses neither reference residuals nor point-model
        # training rows for the rank of the conformity score.
        self.cal_residuals = r[b].copy()
        self.cal_groups = self.group_ids(A[b],f[b])
        self.thresholds = np.unique(np.quantile(G,np.linspace(0,1,101)))
        self.diagnostics = dict(reference_rows=len(a),conformal_rows=len(b),
                                screening_rows=len(pilot),conditional_axis=self.axis,
                                conditional_signal=self.signal,
                                groups=[len(z) for z in self.groups],
                                conditional=bool(self.axis!=-2))
        return self

    def group_ids(self,A,f):
        if self.axis==-2:
            return np.zeros(len(f),dtype=int)
        z = f if self.axis==-1 else A[:,self.axis]
        return np.searchsorted(self.cuts,z,side="right")

    def _quantiles(self,q):
        return np.asarray([self.global_residuals[
            np.minimum(np.searchsorted(c,q,side="left"),len(c)-1)]
            for c in self.group_cdf])

    def quantiles(self, groups, levels):
        q = _levels(levels,"quantiles")
        if np.any((q<=0)|(q>=1)):
            raise ValueError("quantiles must lie strictly between zero and one")
        return self._quantiles(q)[groups]

    def cdf(self, groups, thresholds):
        # thresholds may vary by query row (response-scale CDF).
        t = np.asarray(thresholds,dtype=float)
        if t.ndim==1:
            t = np.broadcast_to(t,(len(groups),len(t)))
        out = np.empty(t.shape)
        for g in range(len(self.groups)):
            mask = groups==g
            if not mask.any():
                continue
            v = t[mask]
            local = np.searchsorted(self.groups[g],v,side="right")/len(self.groups[g])
            glob = np.searchsorted(self.global_residuals,v,side="right")/len(self.global_residuals)
            w = self.mix[g]
            out[mask] = (1-w)*glob+w*local
        return np.clip(out,0.,1.)

    def interval(self, groups, coverage):
        c = float(coverage)
        if not 0<c<1:
            raise ValueError("coverage must lie strictly between zero and one")
        q = self._quantiles(np.array([(1-c)/2,(1+c)/2]))
        g = self.cal_groups
        r = self.cal_residuals
        s = np.maximum.reduce([q[g,0]-r,r-q[g,1],np.zeros(len(r))])/self.scale[g]
        # Finite-sample split-conformal order statistic. No interpolation
        # or clipping to the largest score for unattainable coverage.
        rank = int(np.ceil((len(s)+1)*c))
        inflation = float(np.partition(s,rank-1)[rank-1]) if rank<=len(s) else np.inf
        width = inflation*self.scale[groups]
        return np.column_stack([q[groups,0]-width,q[groups,1]+width])
