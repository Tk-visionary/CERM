"""First shared-basis compiler for additional loss/output families.

Reuse the structured Recipes coordinate grammar. Fit a common ridge
pilot to all standardized target columns, then score extra hinge and
quadratic recipes by aggregate residual signal across outputs. A single
basis is learned for all heads; no per-class tree or independent CERM
compiler. This is a bounded fixed-dictionary reference path, not the
Stage182 regional/histogram perturbation search.
"""
import numpy as np
from .growth import Recipes
from .optimizers import solve_moments


class SharedBasis:
    def __init__(self, random_state=0, extra=32):
        self.random_state = random_state
        self.extra = extra

    def fit_transform(self, X, target, sample_weight=None):
        Y = np.asarray(target, float)
        if Y.ndim == 1:
            Y = Y[:,None]
        self.grammar = Recipes(X)
        C = self.grammar.coords(X)
        d = X.shape[1]
        base = [("one",)]+[("raw",j) for j in range(d)]+[
            ("rank",j) for j in range(d)]+[("hinge",j,.5) for j in range(d)]
        A = self.grammar.matrix(C,base)
        # Ignore constant columns when forming the representation target.
        if sample_weight is None:
            sd = Y.std(axis=0)
            T = (Y-Y.mean(axis=0))/np.where(sd>1e-12,sd,1.)
            WA = A
        else:
            mu = np.average(Y,axis=0,weights=sample_weight)
            sd = np.sqrt(np.average((Y-mu)**2,axis=0,weights=sample_weight))
            T = (Y-mu)/np.where(sd>1e-12,sd,1.)
            WA = sample_weight[:,None]*A
        pen = np.full(A.shape[1],.5);pen[0]=1e-6
        B = solve_moments(A.T@WA,WA.T@T,pen)
        r = T-A@B
        # Bounded pilot avoids a full candidate-by-row matrix at high d.
        ix = np.sort(np.random.default_rng(self.random_state).choice(
            len(X), min(1024,len(X)), replace=False))
        V = tuple(z[ix] for z in C)
        rv = r[ix]
        wi = None if sample_weight is None else sample_weight[ix]
        pool = [("hinge",j,k) for j in range(d) for k in (.125,.25,.375,.625,.75,.875)]
        pool += [("quad",i,j) for i in range(d) for j in range(i,d)]
        scores = []
        for rec in pool:
            z = self.grammar.eval(V,rec)
            if wi is None:
                z = z-z.mean()
                h = z@rv
                denom = z@z
            else:
                z = z-np.average(z,weights=wi)
                h = (wi*z)@rv
                denom = (wi*z)@z
            scores.append(float(h@h/(denom+.5)))
        order = np.argsort(-np.asarray(scores),kind="stable")
        added = [pool[j] for j in order[:self.extra] if scores[j]>1e-12]
        self.grammar.active = base+added
        self.width_ = len(self.grammar.active)
        return self.grammar.matrix(C,self.grammar.active)

    def transform(self, X):
        return self.grammar.matrix(self.grammar.coords(X),self.grammar.active)
