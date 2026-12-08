"""Bounded, training-only screening for wide dense tables.

Keep the established scalar compiler at most 64-dimensional. Search all
input columns with bounded row pilots and blockwise marginal statistics;
optionally recover distributed linear signal with validation-gated ridge
directions from the omitted columns. No d-by-d Gram or exhaustive pairs
are constructed at the original dimension.
"""
import numpy as np
from sklearn.linear_model import Ridge


def representation_target(y, regression, loss):
    y = np.asarray(y)
    if regression:
        y = y.astype(float)
        if not np.isfinite(y).all():
            raise ValueError("y must be finite")
        if loss in ("poisson", "gamma", "tweedie") and np.all(y >= 0):
            y = np.log1p(y)
        return y[:, None] if y.ndim == 1 else y
    from sklearn.utils.multiclass import check_classification_targets, unique_labels
    check_classification_targets(y)
    if y.ndim == 2 and y.shape[1] > 1:
        if not np.isin(y, (0,1)).all():
            raise ValueError("Expected dense 0/1 multilabel indicators")
        return y.astype(float)
    y = y.ravel()
    labels = unique_labels(y)
    if len(labels) == 2:
        return (y == labels[1]).astype(float)[:, None]
    out = np.zeros((len(y),len(labels)))
    out[np.arange(len(y)),np.searchsorted(labels,y)] = 1.
    return out


def _standardize(Y, w):
    mu = np.average(Y,axis=0,weights=w)
    sd = np.sqrt(np.average((Y-mu)**2,axis=0,weights=w))
    return (Y-mu)/np.where(sd>1e-12,sd,1.)


def _bounded_columns(X, ix, start, stop):
    return np.asarray(X[ix,start:stop],dtype=float)


class WideReducer:
    """Keep direct axes and a few validated residual projections.

    The pilot is an internal representation fit, never an outer test set.
    Feature selection is supervised on the supplied training data; the
    downstream compiler's internal holdout is not independent of it.
    """

    def __init__(self, seed, max_axes=48, max_projections=4, pilot_cap=1024):
        self.seed = seed
        self.max_axes = max_axes
        self.max_projections = max_projections
        self.pilot_cap = pilot_cap

    def fit(self, X, target, weights=None):
        n,d = X.shape
        rng = np.random.default_rng(self.seed+20101)
        ix = np.sort(rng.choice(n,min(n,self.pilot_cap),replace=False))
        w = np.ones(len(ix)) if weights is None else np.asarray(weights[ix],float)
        w = w/w.mean()
        Y = _standardize(target[ix],w)
        # A small fixed sketch bounds output-side screening work.
        if Y.shape[1]>16:
            Y = Y @ (rng.choice([-1.,1.],size=(Y.shape[1],16))/np.sqrt(Y.shape[1]))
        # Standardized linear and two nonlinear marginal tests. Blocked
        # products are O(pilot*d*min(K,16)), not O(d^2).
        score = np.empty(d)
        for lo in range(0,d,64):
            hi = min(d,lo+64)
            Z = np.clip(_standardize(_bounded_columns(X,ix,lo,hi),w),-6.,6.)
            best = np.zeros(hi-lo)
            for V in (Z, np.abs(Z), (Z>0).astype(float)):
                V = V-np.average(V,axis=0,weights=w)
                h = V.T@(w[:,None]*Y)
                v = np.sum(w[:,None]*V*V,axis=0)
                best = np.maximum(best,np.sum(h*h,axis=1)/(v+1.)/w.sum())
            score[lo:hi] = best
        # Use fewer nuisance axes when n is small; retain at least 12.
        count = min(self.max_axes,max(12,int(np.sqrt(n)*1.5)),d)
        self.selected = np.sort(np.argsort(-score,kind="stable")[:count])
        self.scores = score[self.selected].copy()
        self.omitted = np.setdiff1d(np.arange(d),self.selected)
        self.mean = np.empty(0)
        self.scale = np.empty(0)
        self.projection = np.empty((0,0))
        self.projection_gain = []
        self.pilot_rows = len(ix)
        # Train a bounded linear residual head on omitted features. Only
        # directions that improve a separate pilot validation set enter
        # the downstream nonlinear model. Skip when there is too little
        # pilot data, or for exceptionally wide matrices with a large
        # temporary dense pilot. All columns were still screened above.
        if len(ix)<80 or not len(self.omitted) or len(ix)*len(self.omitted)>8_000_000:
            return self
        perm = rng.permutation(len(ix))
        a,b = perm[:int(.75*len(ix))],perm[int(.75*len(ix)):]
        Z = X[np.ix_(ix,self.selected)]
        Z = _standardize(Z,w)
        Z = np.c_[np.ones(len(Z)),Z,np.abs(Z)]
        # Residualize the direct axes, including simple nonlinear terms.
        pilot = Ridge(alpha=2.,fit_intercept=False,solver="lsqr",max_iter=40)
        pilot.fit(Z[a],Y[a],sample_weight=w[a])
        E = Y-np.asarray(pilot.predict(Z)).reshape(Y.shape)
        # At most four output directions, selected by residual variance.
        cols = np.argsort(-np.sum(w[a,None]*E[a]**2,axis=0),kind="stable")[:self.max_projections]
        if not len(cols):
            return self
        P = X[np.ix_(ix,self.omitted)]
        mu = np.average(P[a],axis=0,weights=w[a])
        sd = np.sqrt(np.average((P[a]-mu)**2,axis=0,weights=w[a]))
        sd = np.where(sd>1e-12,sd,1.)
        P = np.clip((P-mu)/sd,-6.,6.)
        # Ridge regularization scales with the omitted width. LSQR uses
        # matrix-vector products rather than forming a feature Gram.
        ridge = Ridge(alpha=max(4.,.05*P.shape[1]),fit_intercept=False,
                      solver="lsqr",max_iter=30,tol=1e-4)
        ridge.fit(P[a],E[a][:,cols],sample_weight=w[a])
        coef = np.atleast_2d(ridge.coef_).T
        pred = P[b]@coef
        old = E[b][:,cols]**2
        diff = old-(E[b][:,cols]-pred)**2
        gain = np.average(diff,axis=0,weights=w[b])
        base = np.average(old,axis=0,weights=w[b])
        # A conservative positive gain threshold reduces noisy directions.
        neff = w[b].sum()**2/np.sum(w[b]**2)
        se = np.sqrt(np.average((diff-gain)**2,axis=0,weights=w[b])/neff)
        accept = (gain > .01*base+.5*se) & np.isfinite(gain)
        if np.any(accept):
            self.mean,self.scale = mu,sd
            self.projection = coef[:,accept].copy()
            self.projection_gain = gain[accept].tolist()
        return self

    def transform(self,X):
        base = X[:,self.selected]
        if not self.projection.size:
            return base
        # Bounded blocks avoid a full n-by-d normalized copy at inference.
        out = np.empty((len(X),self.projection.shape[1]))
        step = max(1,min(1024,1_000_000//len(self.omitted)))
        for lo in range(0,len(X),step):
            hi = min(len(X),lo+step)
            P = np.clip((X[lo:hi,self.omitted]-self.mean)/self.scale,-6.,6.)
            out[lo:hi] = P@self.projection
        return np.column_stack([base,out])

    def diagnostics(self):
        return dict(selected_axes=self.selected.tolist(),
                    supervised_projections=len(self.projection_gain),
                    projection_validation_gain=self.projection_gain,
                    screening_rows=self.pilot_rows,
                    active_features=len(self.selected)+len(self.projection_gain))
