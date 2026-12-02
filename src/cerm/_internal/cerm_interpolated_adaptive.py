"""Research-only adaptive matrix-free ridge selection.

Approximate Krylov vectors and landmark preconditioners are untrusted.
Only independently outward-enclosed score intervals may exclude a shift.
A caller must certify the full-grid winner or repeat guarded numerical
selection without using these approximate scores.
"""
from __future__ import annotations

from itertools import chain

import numpy as np
from scipy import linalg

from .cerm_interpolated_certificate import (
    CertificateUnavailable, Interval, _down, _up,
)
from .cerm_interpolated_krylov import shared_shifted_krylov
from .cerm_interpolated_operator import PackedSplineBasis, matrix_free_ridge_path
from .cerm_interpolated_cache import make_partial_csr
from .cerm_training_core_runtime import TrainingCoreUnavailable

_UNKNOWN = (0., np.inf)
_WORK_BYTES = 32 * 1024**2
_CACHE_BYTES = 2 * 1024**2


def _center(x):
    return x-x.mean()


def _dot(x,y):
    return x.multiply(y).total()


class DirectionalRidgeBounds:
    """Tighter primal/dual bounds on the exact represented validation score."""

    def __init__(self, certificate):
        self.cert = certificate
        n = certificate.train.operator.shape[0]
        self.mu = certificate.train.apply(Interval.point(np.ones(n)),True).divide(n)
        # E||B-mu||^2 = E||B||^2 - 2 E[B] mu + ||mu||^2.
        # Use the independently verified uncentered row RMS upper bound.
        b = certificate.valid.row_rms_upper
        mean_bmu = certificate.valid.apply(self.mu).mean()
        trace = Interval.point(_up(b*b))-mean_bmu.positive_scale(2.)+self.mu.square().total()
        if trace.hi < 0.:
            raise CertificateUnavailable("negative centered row norm upper bound")
        self.row_rms = min(certificate.row_rms,float(trace.sqrt().hi))

    def evaluate(self,vector,alpha,dual=False,*,incumbent=np.inf):
        c = self.cert
        if not np.isfinite(alpha) or alpha<=0.:
            raise CertificateUnavailable("invalid ridge shift")
        if dual:
            x = Interval.point(vector).checked()
            w = c.train.apply(_center(x),True)
            prediction = c.train.apply(w)
            residual = _center(prediction)+x.positive_scale(alpha)-c.centered_y
            denom = float(_down(2.*Interval.point(alpha).sqrt().lo))
        else:
            w,prediction,residual = c._primal_state(vector,alpha)
            denom = alpha
        if denom<=0.:
            raise CertificateUnavailable("invalid ridge error denominator")
        error = float(_up(residual.norm().hi/denom))
        d = c.valid.apply(w)+c.mean-prediction.mean()-c.y_valid
        score = d.rms()
        radius = _up(self.row_rms*error)
        low = max(0.,float(_down(score.lo-radius)))
        high = float(_up(score.hi+radius))
        # Any represented vector v is valid. Choosing the midpoint of the
        # residual interval is only a heuristic; its exact dyadic value is
        # used in every bound. This avoids assuming d itself is exact.
        v = Interval.point(.5*d.lo+.5*d.hi).checked()
        if low<=incumbent and np.any(v.lo):
            g = c.valid.apply(v,True)-self.mu.multiply(v.total())
            numerator = _down(_dot(v,d).lo-_up(g.norm().hi*error))
            divisor = _up(v.norm().hi*Interval.point(v.lo.size).sqrt().hi)
            if numerator>0. and divisor>0.:
                low = max(low,float(_down(numerator/divisor)))
        result = Interval(np.asarray(low),np.asarray(high)).checked()
        return (float(result.lo),float(result.hi)),float(.5*score.lo+.5*score.hi)


class _CenteredSystem:
    def __init__(self,operator,y,*,dual=None):
        self.operator = operator
        self.n,self.p = operator.shape
        self.mean = operator.rmatvec(np.full(self.n,1./self.n))
        self.ymean = float(np.mean(y))
        self.yc = np.asarray(y)-self.ymean
        self.dual = self.n<self.p if dual is None else bool(dual)
        self.rhs = self.yc if self.dual else self.adjoint(self.yc)
        self.diagonal = None

    def forward(self,w):
        z = self.operator.matvec(w)
        return z-z.mean()

    def adjoint(self,u):
        return self.operator.rmatvec(u-u.mean())

    def matvec(self,x):
        if self.dual:
            return self.forward(self.adjoint(x))
        return self.operator.normal_matvec(x)-self.n*self.mean*(self.mean@x)

    def coefficients(self,x):
        w = self.adjoint(x) if self.dual else x
        return w,self.ymean-float(self.mean@w)

    def preconditioner(self,alpha,basis):
        if basis is not None:
            U,ev = basis
            gain = ev/(ev+alpha)
            return lambda v:(v-U@(gain*(U.T@v)))/alpha
        if self.dual:
            return lambda v:v
        if self.diagonal is None:
            self.diagonal = np.maximum(self.operator.gram_diagonal()-self.n*self.mean**2,0.)
        return lambda v:v/(self.diagonal+alpha)


def _landmark_basis(system,seed,threads):
    """Bound rank/array sizes, not process peak RSS or LAPACK workspace.

    The low-rank factor is used only to propose solutions. No exactness of
    the landmark Gram, spectral decomposition or BLAS is assumed.
    """
    if not system.dual or system.operator.core is None:
        return None
    n = system.n
    order = system.operator.order
    # Conservative allowance for simultaneously held tall arrays and small
    # matrices. At very large n disable the landmark path instead of
    # allocating an unbounded cross-kernel.
    rank = min(128,n-1,_WORK_BYTES//(8*(order+9)*max(1,n+128)))
    if rank<8:
        return None
    ix = np.sort(np.random.default_rng(seed).choice(n,rank,replace=False))
    # Reuse the already packed training basis. Landmark rows need only a
    # small indexed copy, rather than a second full training packing.
    packed = system.operator.base.packed
    subset = object.__new__(PackedSplineBasis)
    subset.indices = np.ascontiguousarray(packed.indices[ix])
    subset.values = np.ascontiguousarray(packed.values[ix])
    subset.cards = packed.cards
    kernels = system.operator.core.interpolated_kernel(packed,subset,order,threads)
    if kernels is None:
        return None
    C = kernels[-1].copy()
    del kernels
    meanK = system.operator.matvec(system.mean)
    C -= meanK[:,None]
    C -= meanK[ix][None,:]
    C += meanK.mean()
    W = .5*(C[ix,:]+C[ix,:].T)
    eig,Q = linalg.eigh(W,check_finite=True)
    keep = eig>1e-10*max(1.,eig[-1])
    if not np.any(keep):
        return None
    F = (C@Q[:,keep])/np.sqrt(eig[keep])
    del C
    ev,V = linalg.eigh(F.T@F,check_finite=True)
    keep = ev>1e-10*max(1.,ev[-1])
    if not np.any(keep):
        return None
    ev = ev[keep]
    U = np.ascontiguousarray((F@V[:,keep])/np.sqrt(ev))
    if not np.isfinite(U).all():
        return None
    return U,ev


def _basis(system,seed,threads):
    try:
        return _landmark_basis(system,seed,threads)
    except (linalg.LinAlgError,ValueError,FloatingPointError,MemoryError,TrainingCoreUnavailable,OSError):
        return None


def _proposals(system,alphas,steps):
    dim = len(system.rhs)
    budget = min(steps,max(1,_WORK_BYTES//(8*max(1,dim))))
    try:
        x,_,k = shared_shifted_krylov(system.matvec,system.rhs,alphas,budget,rtol=1e-12)
        return x,k
    except (linalg.LinAlgError,ValueError,FloatingPointError):
        return np.zeros((len(alphas),dim)),0


def _checkpoints(system,alpha,x,basis,budget,chunk=16):
    """Yield untrusted finite PCG proposals, stopping on breakdown."""
    x = x.copy()
    def matvec(v):
        return system.matvec(v)+alpha*v
    precondition = system.preconditioner(alpha,basis)
    r = system.rhs-matvec(x)
    z = precondition(r)
    p = z.copy()
    rz = float(r@z)
    threshold = 1e-11*max(1.,np.linalg.norm(system.rhs))
    for k in range(1,budget+1):
        Ap = matvec(p)
        den = float(p@Ap)
        if not np.isfinite(den) or den<=0. or not np.isfinite(rz) or rz<=0.:
            return
        step = rz/den
        x += step*p
        r -= step*Ap
        if not np.isfinite(x).all() or not np.isfinite(r).all():
            return
        done = np.linalg.norm(r)<=threshold
        if k%chunk==0 or k==budget or done:
            yield k,x.copy()
        if done:
            return
        z = precondition(r)
        new = float(r@z)
        p = z+(new/rz)*p
        rz = new


def _intersection(a,b):
    result = max(a[0],b[0]),min(a[1],b[1])
    if result[0]>result[1]:
        raise CertificateUnavailable("inconsistent adaptive score enclosures")
    return result


def adaptive_matrix_free_scores(operator,valid,y,y_valid,alphas,certificate,incumbent,
                                *,steps=96,seed=17,threads=1,maxiter=640,cache_bytes=None):
    """Yield (shift, approximate score or None, interval, diagnostics).

    A None score means strict certified elimination. Surviving approximate
    scores must never decide an uncertified global tie. Legacy refinement
    handles unavailable/loose bounds or PCG breakdown. On contradictory
    intervals the caller must discard this entire attempted selection.
    """
    alphas = tuple(float(a) for a in alphas)
    directional = None
    if certificate is not None:
        try:
            directional = DirectionalRidgeBounds(certificate)
        except (CertificateUnavailable,FloatingPointError):
            pass
    cache = make_partial_csr(operator,(_CACHE_BYTES if cache_bytes is None else cache_bytes)
                               if directional is not None else 0)
    system = _CenteredSystem(cache,y)
    if directional is not None:
        proposals,k = _proposals(system,alphas,steps)
        basis = _basis(system,seed,threads)
    else:
        proposals,k,basis = None,0,None
    best = incumbent
    for i in sorted(range(len(alphas)),key=lambda i:-alphas[i]):
        alpha = alphas[i]
        stats = {"solver":"adaptive_matrix_free","dual":system.dual,
                 "krylov_steps":k,"preconditioner_rank":0 if basis is None else len(basis[1]),
                 "preconditioner_bytes":0 if basis is None else basis[0].nbytes+basis[1].nbytes,
                 "refinement_steps":0,"certificates":0,"unavailable":0,"fallback":False,
                 "cached_rows":cache.cached_rows,"partial_csr_bytes":cache.cache_bytes}
        bound = _UNKNOWN
        score = None
        if directional is not None:
            def evaluate(x):
                nonlocal bound,score
                try:
                    current,estimate = directional.evaluate(x,alpha,system.dual,incumbent=best)
                except (CertificateUnavailable,FloatingPointError):
                    stats["unavailable"] += 1
                    return
                bound = _intersection(bound,current)
                score = estimate
                stats["certificates"] += 1
            def resolved():
                return bound[0]>best or (np.isfinite(bound[1]) and
                    bound[1]-bound[0]<=1e-3*max(1.,bound[1]))
            latest = proposals[i]
            evaluate(latest)
            if not resolved():
                for j,x in _checkpoints(system,alpha,latest,basis,maxiter,chunk=32):
                    latest = x
                    stats["refinement_steps"] = j
                    evaluate(x)
                    if resolved():
                        break
            if bound[0]>best:
                stats["solver"] = "certified_adaptive_screened"
                yield alpha,None,bound,stats
                continue
        else:
            def resolved():
                return False
        if directional is not None and system.dual and not resolved():
            primal = _CenteredSystem(cache,y,dual=False)
            w,_ = system.coefficients(latest)

            def evaluate_primal(coef):
                nonlocal score,bound
                try:
                    current,estimate = directional.evaluate(coef,alpha,False,incumbent=best)
                except (CertificateUnavailable,FloatingPointError):
                    stats["unavailable"] += 1
                    return
                bound = _intersection(bound,current)
                score = estimate
                stats["certificates"] += 1

            evaluate_primal(w)
            if not resolved():
                for j,w in _checkpoints(primal,alpha,w,None,maxiter,chunk=32):
                    stats["primal_switch_steps"] = j
                    evaluate_primal(w)
                    if resolved():
                        break
                stats["refinement_steps"] += stats.get("primal_switch_steps",0)
            if bound[0]>best:
                stats["solver"] = "certified_adaptive_screened_primal_switch"
                yield alpha,None,bound,stats
                continue
        if not resolved():
            stats["fallback"] = True
            w,b,diagnostic = next(matrix_free_ridge_path(operator,y,(alpha,),steps))
            stats["fallback_solver"] = diagnostic["solver"]
            score = float(np.sqrt(np.mean((valid@w+b-y_valid)**2)))
            if certificate is not None:
                def verify_primal(coef):
                    nonlocal bound
                    try:
                        if directional is None:
                            current = certificate.primal(coef,alpha)
                        else:
                            current,_ = directional.evaluate(coef,alpha,False,incumbent=best)
                    except (CertificateUnavailable,FloatingPointError):
                        stats["unavailable"] += 1
                        return
                    bound = _intersection(bound,current)
                    stats["certificates"] += 1

                verify_primal(w)
                # A numerically acceptable primal solution may still have
                # a wide certificate for tiny alpha. Use it as a warm
                # start for a bounded, independently certified refinement.
                if directional is not None and not resolved():
                    primal = _CenteredSystem(cache,y,dual=False)
                    for j,coef in _checkpoints(primal,alpha,w,None,maxiter,chunk=32):
                        stats["primal_certificate_refinement_steps"] = j
                        verify_primal(coef)
                        if resolved():
                            if bound[0]<=best:
                                w,b = primal.coefficients(coef)
                                score = float(np.sqrt(np.mean((valid@w+b-y_valid)**2)))
                            break
                    stats["refinement_steps"] += stats.get("primal_certificate_refinement_steps",0)
            if bound[0]>best:
                stats["solver"] = "certified_adaptive_screened_after_fallback"
                yield alpha,None,bound,stats
                continue
        if score is None or not np.isfinite(score):
            raise linalg.LinAlgError("nonfinite adaptive validation score")
        best = min(best,bound[1])
        yield alpha,score,bound,stats


def adaptive_matrix_free_refit(operator,y,alpha,*,steps=96,seed=17,threads=1,maxiter=1500,cache_bytes=None):
    """Polish the selected full-data model, with an independent normal check."""
    cache = make_partial_csr(operator,_CACHE_BYTES if cache_bytes is None else cache_bytes)
    system = _CenteredSystem(cache,y)
    reference = _CenteredSystem(operator,y,dual=False)
    x,k = _proposals(system,(alpha,),steps)
    basis = _basis(system,seed,threads)
    rhs = reference.rhs
    tolerance = 1e-7*max(1.,np.linalg.norm(rhs))
    for iteration,proposal in chain(((0,x[0]),),_checkpoints(system,alpha,x[0],basis,maxiter)):
        # Map the chosen iterate back using the original table, not the
        # proposal cache, and reconstruct its reference intercept.
        w = reference.adjoint(proposal) if system.dual else proposal
        b = reference.ymean-float(reference.mean@w)
        # Composed centered operations, independent of the fused normal loop.
        residual = float(np.linalg.norm(reference.adjoint(reference.forward(w))+alpha*w-rhs))
        if (np.isfinite(w).all() and np.isfinite(b) and np.isfinite(residual)
                and np.isfinite(tolerance) and residual<=tolerance):
            return w,b,{"solver":"adaptive_matrix_free_refit","dual":system.dual,
                        "krylov_steps":k,"refinement_steps":iteration,
                        "preconditioner_rank":0 if basis is None else len(basis[1]),
                        "normal_residual":residual,"cached_rows":cache.cached_rows,
                        "partial_csr_bytes":cache.cache_bytes}
    w,b,stats = next(matrix_free_ridge_path(operator,y,(alpha,),steps))
    return w,b,{**stats,"adaptive_refit_fallback":True}
