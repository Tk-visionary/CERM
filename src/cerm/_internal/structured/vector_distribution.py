"""Shared residual strata, weighted empirical marginals and conformal boxes.

The reference partition learns everything except the conformal rank.
For arbitrary reference weights the conformal rows remain unweighted.
For known source-to-target density ratios, the weighted conformal rank
includes a query-specific atom at infinity. These are distinct contracts.
"""
import numpy as np

from .residual_distribution import _levels


def observation_weights(values, n, name="sample_weight"):
    """Validate without dropping rows or silently normalizing weight units."""
    w = np.asarray(values,dtype=float)
    if w.ndim==0:
        w = np.full(n,float(w))
    if w.shape!=(n,) or not np.isfinite(w).all() or np.any(w<0):
        raise ValueError(f"{name} must be finite nonnegative scalar or length-n vector")
    if not np.any(w>0):
        raise ValueError(f"{name} must have positive total weight")
    return w


def effective_size(w):
    if not np.any(w>0):
        return 0.
    v = w/w.max()
    return float(v.sum()**2/(v@v))


class WeightedECDF:
    """Discrete probability measure on positive-weight support points."""

    def __init__(self, values, weights):
        keep = weights>0
        order = np.argsort(values[keep],kind="stable")
        self.values = values[keep][order].copy()
        w = weights[keep][order]
        c = np.cumsum(w/w.max())
        self.mass = np.r_[0.,c/c[-1]]
        self.mass[-1] = 1.

    def cdf(self, thresholds):
        return self.mass[np.searchsorted(self.values,thresholds,side="right")]

    def quantiles(self, levels):
        # Inverse empirical CDF, including the positive-support endpoints.
        ix = np.searchsorted(self.mass[1:],levels,side="left")
        return self.values[np.minimum(ix,len(self.values)-1)]


def weighted_cuts(z, w, q):
    if np.all(w==w[0]):
        return np.quantile(z,q)
    return WeightedECDF(z,w).quantiles(q)


def score_rank(scores, coverage, cal_weight=None, test_weight=None):
    """Conformal quantile, with infinity at the held-out query atom.

    Unweighted: ceil((m+1)*coverage). Weighted: inverse CDF of the
    calibration scores and query atom at infinity. For arbitrary weights
    this is a numerical operation, NOT an automatic validity theorem.
    """
    if cal_weight is None:
        rank = int(np.ceil((len(scores)+1)*coverage))
        return float(np.partition(scores,rank-1)[rank-1]) if rank<=len(scores) else np.inf
    keep = cal_weight>0
    if not np.any(keep):
        return np.full_like(test_weight,np.inf,dtype=float)
    s,w = scores[keep],cal_weight[keep]
    order = np.argsort(s,kind="stable")
    scale = w.max()
    cumulative = np.cumsum(w[order]/scale)
    with np.errstate(over="ignore"):
        target = coverage*(cumulative[-1]+test_weight/scale)
    ix = np.searchsorted(cumulative,target,side="left")
    return np.where(ix<len(s),s[order[np.minimum(ix,len(s)-1)]],np.inf)


class VectorResidualDistribution:
    """One shared partition, K empirical marginals and paired residual scores."""

    def __init__(self, seed, conditional=True, calibration_fraction=.5,
                 weight_mode="reference"):
        self.seed = seed
        self.conditional = conditional
        self.calibration_fraction = calibration_fraction
        self.weight_mode = weight_mode

    def _axis_values(self, A, f, axis, output):
        return f[:,output] if axis==-1 else A[:,axis]

    def fit(self, A, f, y, sample_weight=None):
        n,k = y.shape
        self.n_outputs = k
        frac = float(self.calibration_fraction)
        if not 0<frac<1:
            raise ValueError("calibration_fraction must lie in (0, 1)")
        m = int(np.ceil(n*frac))
        if m<20 or n-m<20:
            raise ValueError("Need at least 20 reference and 20 conformal calibration rows")
        if self.weight_mode not in ("reference","importance"):
            raise ValueError("weight_mode must be 'reference' or 'importance'")
        if self.weight_mode=="importance" and sample_weight is None:
            raise ValueError("Importance calibration requires sample_weight density ratios")
        w = np.ones(n) if sample_weight is None else observation_weights(sample_weight,n)
        rng = np.random.default_rng(self.seed+20191)
        a,b = np.split(rng.permutation(n),[n-m])
        reference_rows = len(a)
        a = a[w[a]>0]
        if len(a)<20:
            raise ValueError("Need at least 20 positive-weight reference rows")
        self.cal_weight = w[b].copy() if self.weight_mode=="importance" else None
        r = y-f
        if not np.isfinite(r).all():
            raise ValueError("Residuals must be finite")
        rr = r[a]
        wr = w[a]/w[a].max()
        if np.any(wr==0):
            keep = wr>0
            a,rr,wr = a[keep],rr[keep],wr[keep]
            if len(a)<20:
                raise ValueError("Need at least 20 numerically positive-weight reference rows")
        # Reference weights do not remove or reweight any conformal rows.
        self.axis = -2
        self.prediction_column = None
        self.cuts = np.empty(0)
        self.signal = 0.
        groups = np.zeros(len(a),dtype=int)
        ii = np.sort(rng.choice(len(a),min(len(a),1024),replace=False))
        pilot = a[ii]
        wp = wr[ii]
        neff = effective_size(wp)
        rp = r[pilot]
        unit = np.maximum([WeightedECDF(np.abs(rp[:,j]),wp).quantiles(.5)
                           for j in range(k)],1e-12)
        # Standardize per output; a large-unit output cannot dominate.
        T = np.concatenate([rp/unit,np.log1p(np.abs(rp)/unit)],axis=1)
        T -= np.average(T,axis=0,weights=wp)
        T /= np.maximum(np.sqrt(np.average(T*T,axis=0,weights=wp)),1e-12)
        if self.conditional and neff>=48:
            nb = min(8,max(2,int(neff)//48))
            candidates = [(-1,j) for j in range(k)]+[(j,None) for j in range(A.shape[1])]
            for axis,output in candidates:
                z = f[pilot,output] if axis==-1 else A[pilot,axis]
                cuts = np.unique(weighted_cuts(z,wp,np.arange(1,nb)/nb))
                cuts = cuts[(cuts>z.min())&(cuts<z.max())]
                if not len(cuts):
                    continue
                g = np.searchsorted(cuts,z,side="right")
                ng = len(cuts)+1
                mass = np.bincount(g,weights=wp,minlength=ng)
                mass2 = np.bincount(g,weights=wp*wp,minlength=ng)
                if np.any(mass<=0) or np.any(mass*mass/np.maximum(mass2,1e-300)<12):
                    continue
                sums = np.zeros((ng,T.shape[1]))
                np.add.at(sums,g,wp[:,None]*T)
                # Average over output dimensions, retain scalar gain scale.
                gain = float(np.sum(sums*sums/mass[:,None])/wp.sum()/k)
                gain -= (2.*len(cuts)+2.*np.log1p(len(candidates)))/neff
                if gain>max(.04,self.signal):
                    zfull = f[a,output] if axis==-1 else A[a,axis]
                    gf = np.searchsorted(cuts,zfull,side="right")
                    if any(np.count_nonzero(gf==j)<12 or effective_size(wr[gf==j])<12
                           for j in range(ng)):
                        continue
                    self.axis,self.prediction_column,self.cuts,self.signal = axis,output,cuts,gain
                    groups = gf
        self.global_ecdf = [WeightedECDF(rr[:,j],wr) for j in range(k)]
        self.local_ecdf = []
        group_counts = []
        group_effective = []
        for g in range(len(self.cuts)+1):
            mask = groups==g
            self.local_ecdf.append([WeightedECDF(rr[mask,j],wr[mask]) for j in range(k)])
            group_counts.append(int(mask.sum()))
            group_effective.append(effective_size(wr[mask]))
        eff = np.asarray(group_effective)
        self.mix = eff/(eff+16.)
        if self.axis==-2:
            self.mix[:]=0.
        # Store cumulative mixture on global support; local support is a
        # subset, so inverse quantiles need no interpolation or root search.
        self.group_cdf = []
        for g,row in enumerate(self.local_ecdf):
            cdfs = []
            for j,local in enumerate(row):
                glob = self.global_ecdf[j]
                v = glob.values
                c = (1-self.mix[g])*glob.cdf(v)+self.mix[g]*local.cdf(v)
                c[-1]=1.
                cdfs.append(c)
            self.group_cdf.append(cdfs)
        q = self._quantiles(np.array([.25,.75]))
        floor = np.maximum(.05*np.asarray([
            WeightedECDF(np.abs(rr[:,j]),wr).quantiles(.75) for j in range(k)]),1e-12)
        self.scale = np.maximum((q[:,:,1]-q[:,:,0])/1.349,floor)
        self.cal_residuals = r[b].copy()
        self.cal_groups = self.group_ids(A[b],f[b])
        self.thresholds = np.stack([d.quantiles(np.linspace(0,1,101)) for d in self.global_ecdf])
        self.diagnostics = dict(reference_rows=reference_rows,
                                positive_reference_rows=len(a),
                                reference_effective_rows=effective_size(wr),
                                conformal_rows=len(b),
                                conformal_effective_rows=(len(b) if self.cal_weight is None
                                                          else effective_size(self.cal_weight)),
                                screening_rows=len(pilot),
                                conditional_axis=self.axis,
                                prediction_column=self.prediction_column,
                                conditional_signal=self.signal,
                                groups=group_counts,
                                group_effective_rows=group_effective,
                                conditional=self.axis!=-2,
                                outputs=k,
                                weight_mode=self.weight_mode,
                                weighted_reference=sample_weight is not None,
                                coverage_assumption=("known_covariate_shift" if self.weight_mode=="importance"
                                                     else "exchangeability"))
        return self

    def group_ids(self,A,f):
        if self.axis==-2:
            return np.zeros(len(A),dtype=int)
        z = self._axis_values(A,f,self.axis,self.prediction_column)
        return np.searchsorted(self.cuts,z,side="right")

    def _quantiles(self,q):
        return np.asarray([[self.global_ecdf[j].values[np.minimum(
            np.searchsorted(c,q,side="left"),len(c)-1)] for j,c in enumerate(row)]
            for row in self.group_cdf])

    def quantiles(self,groups,levels):
        q = _levels(levels,"quantiles")
        if np.any((q<=0)|(q>=1)):
            raise ValueError("quantiles must lie strictly between zero and one")
        return self._quantiles(q)[groups]

    def cdf(self,groups,thresholds):
        t = np.asarray(thresholds,dtype=float)
        if t.ndim==2:
            t = np.broadcast_to(t,(len(groups),*t.shape))
        out = np.empty(t.shape)
        for g,row in enumerate(self.local_ecdf):
            mask = groups==g
            if not np.any(mask):
                continue
            w = self.mix[g]
            for j,local in enumerate(row):
                v = t[mask,j,:]
                out[mask,j,:] = (1-w)*self.global_ecdf[j].cdf(v)+w*local.cdf(v)
        return np.clip(out,0.,1.)

    def interval(self,groups,coverage,*,simultaneous=False,test_weight=None):
        c = float(coverage)
        if not 0<c<1:
            raise ValueError("coverage must lie strictly between zero and one")
        if self.cal_weight is not None:
            if test_weight is None:
                raise ValueError("Importance calibration requires test_weight density ratios")
            test_weight = observation_weights(test_weight,len(groups),"test_weight")
            if np.any(test_weight<=0):
                raise ValueError("test_weight density ratios must be positive")
        elif test_weight is not None:
            raise ValueError("test_weight is only used with importance calibration")
        q = self._quantiles(np.array([(1-c)/2,(1+c)/2]))
        g,r = self.cal_groups,self.cal_residuals
        s = np.maximum.reduce([q[g,:,0]-r,r-q[g,:,1],np.zeros_like(r)])/self.scale[g]
        if simultaneous:
            inflation = score_rank(s.max(axis=1),c,self.cal_weight,test_weight)
            if np.ndim(inflation):
                inflation = inflation[:,None]
        else:
            inflation = np.stack([score_rank(s[:,j],c,self.cal_weight,test_weight)
                                  for j in range(self.n_outputs)],axis=-1)
        width = inflation*self.scale[groups]
        return np.stack([q[groups,:,0]-width,q[groups,:,1]+width],axis=-1)
