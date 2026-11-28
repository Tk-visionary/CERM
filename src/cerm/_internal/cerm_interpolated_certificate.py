"""Outward binary64 bounds for the exact represented spline-table ridge problem.

The input numbers are the packed binary64 univariate spline weights, targets
and penalties, interpreted as exact dyadic reals. Tensor products are exact
real products. No claim is made about error in upstream B-spline evaluation.
Native dot loops have a known operation count; BLAS/solver outputs are only
untrusted candidate vectors. Unsupported arithmetic environments fail open.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import numpy as np
from .cerm_interpolated_operator import TensorTableOperator
from .cerm_training_core_runtime import TrainingCoreUnavailable

_MIN = 2.**-200
_MAX = 2.**120
_U = 2.**-53


class CertificateUnavailable(RuntimeError):
    """No pruning is authorized by an unavailable certificate."""


def _down(x):
    return np.nextafter(x,-np.inf)


def _up(x):
    return np.nextafter(x,np.inf)


@dataclass(frozen=True)
class Interval:
    lo: np.ndarray
    hi: np.ndarray

    @staticmethod
    def point(x):
        value = np.asarray(x,dtype=np.float64)
        return Interval(value,value)

    def checked(self):
        if (not np.isfinite(self.lo).all() or not np.isfinite(self.hi).all()
                or np.any(self.lo>self.hi)):
            raise CertificateUnavailable("nonfinite or invalid interval")
        return self

    def __add__(self,other):
        return Interval(_down(self.lo+other.lo),_up(self.hi+other.hi)).checked()

    def __sub__(self,other):
        return Interval(_down(self.lo-other.hi),_up(self.hi-other.lo)).checked()

    def positive_scale(self,value):
        if not np.isfinite(value) or value<0:
            raise CertificateUnavailable("invalid nonnegative multiplier")
        return Interval(_down(self.lo*value),_up(self.hi*value)).checked()

    def multiply(self,other):
        products = np.stack((self.lo*other.lo,self.lo*other.hi,
                             self.hi*other.lo,self.hi*other.hi))
        return Interval(_down(products.min(axis=0)),_up(products.max(axis=0))).checked()

    def divide(self,value):
        if not np.isfinite(value) or value<=0:
            raise CertificateUnavailable("invalid positive divisor")
        return Interval(_down(self.lo/value),_up(self.hi/value)).checked()

    def square(self):
        lower = np.where((self.lo<=0)&(self.hi>=0),0.,
                         np.minimum(np.abs(self.lo),np.abs(self.hi)))
        upper = np.maximum(np.abs(self.lo),np.abs(self.hi))
        return Interval(np.maximum(0.,_down(lower*lower)),_up(upper*upper)).checked()

    def sqrt(self):
        # Verify both square-root endpoints by exact rational comparison.
        # sqrt is used for scalar RMS/norm reductions; this does not rely on
        # the platform libm being correctly rounded.
        def endpoint(values,upper):
            values = np.maximum(values,0.)
            result = np.empty_like(values,dtype=np.float64)
            for index in np.ndindex(values.shape):
                x = float(values[index])
                if x==0.:
                    result[index] = 0.
                    continue
                target = Fraction.from_float(x)
                r = float(np.sqrt(x))
                for _ in range(8):
                    square = Fraction.from_float(r)**2
                    if (square>=target if upper else square<=target):
                        result[index] = r
                        break
                    r = float(_up(r) if upper else _down(r))
                else:
                    raise CertificateUnavailable("cannot enclose square root")
            return result
        return Interval(endpoint(self.lo,False),endpoint(self.hi,True)).checked()

    def total(self):
        """Outward pairwise reduction, with no unspecified BLAS summation."""
        lo,hi = np.ravel(self.lo),np.ravel(self.hi)
        if len(lo)==0:
            return Interval.point(0.)
        width = 1 << (len(lo)-1).bit_length()
        if width!=len(lo):
            lo = np.pad(lo,(0,width-len(lo)))
            hi = np.pad(hi,(0,width-len(hi)))
        while len(lo)>1:
            lo = _down(lo[::2]+lo[1::2])
            hi = _up(hi[::2]+hi[1::2])
        return Interval(lo[0],hi[0]).checked()

    def mean(self):
        if self.lo.size<1:
            raise CertificateUnavailable("empty interval mean")
        return self.total().divide(self.lo.size)

    def norm(self):
        return self.square().total().sqrt()

    def rms(self):
        return self.square().mean().sqrt()


class VerifiedTable:
    """Known native local-support dot loop, with an outward error envelope."""

    def __init__(self,parts,order,*,operator=None):
        # An internally supplied operator already owns the identical packed
        # basis. Share it instead of doubling the large training storage.
        self.operator = (TensorTableOperator(parts,order,native=True)
                         if operator is None else operator)
        op = self.operator
        if op.order!=order:
            raise CertificateUnavailable("inconsistent certificate order")
        if op.core is None or not op.core.interpolated_binary64_ok():
            raise CertificateUnavailable("verified binary64 native loop unavailable")
        weights = op.packed.values
        nonzero = weights[weights!=0.]
        if np.any(nonzero<_MIN) or np.any(nonzero>2.):
            raise CertificateUnavailable("spline weight exponent/sign outside certificate budget")
        slots = weights.shape[2]
        self.terms = sum(slots**len(js) for js in op.combinations)
        if max(self.terms,op.shape[0])>2**24:
            raise CertificateUnavailable("dot term count exceeds certificate budget")
        self.row_rms_upper = self._row_rms_upper()

    def _row_rms_upper(self):
        # Exact squared row norms via elementary symmetric products.
        op = self.operator
        w = op.packed.values
        g = np.zeros(w.shape[:2])
        for slot in range(w.shape[2]):
            g = _up(g+_up(w[:,:,slot]*w[:,:,slot]))
        accum = [np.zeros(len(w)) for _ in range(op.order)]
        for j in range(g.shape[1]):
            for k in range(min(j+1,op.order)-1,0,-1):
                accum[k] = _up(accum[k]+_up(accum[k-1]*g[:,j]))
            accum[0] = _up(accum[0]+g[:,j])
        total = accum[0]
        for k in range(1,op.order):
            total = _up(total+_up(accum[k]/(k*k)))
        return float(Interval(np.zeros_like(total),total).mean().sqrt().hi)

    def _point(self,x,transpose):
        x = np.asarray(x,dtype=np.float64)
        if (not np.isfinite(x).all() or np.any(np.abs(x)>_MAX)
                or np.any((x!=0.)&(np.abs(x)<_MIN))):
            raise CertificateUnavailable("dot input exponent outside certificate budget")
        op = self.operator
        if not op.core.interpolated_binary64_ok():
            raise CertificateUnavailable("rounding environment changed")
        try:
            midpoint,absolute = op.core.interpolated_table_mv_abs(
                op.packed,op.blocks,op.offsets,x,transpose)
        except TrainingCoreUnavailable as exc:
            raise CertificateUnavailable("native dot unavailable") from exc
        if (not np.isfinite(midpoint).all() or not np.isfinite(absolute).all()
                or np.any(absolute<0)):
            raise CertificateUnavailable("invalid native dot")
        m = op.shape[0] if transpose else self.terms
        # At most m additions and <= 4 multiplications per term. The
        # checked exponent window excludes overflow and underflow: a
        # triple weight times x has magnitude >=2^-801 before rounding;
        # rounded products, including a possible final FMA product, are
        # on a dyadic lattice no finer than 2^-908. Cancellation cannot
        # create a nonzero subnormal. At most 2^24 terms, each <=2^123,
        # also exclude overflow.
        # For k=m+8, gamma_k <=2ku and gamma_k/(1-gamma_k) <=4ku.
        # 8ku is a strict dyadic envelope, also covering FMA contraction.
        factor = 8*(m+8)*_U
        radius = _up(factor*absolute)
        return Interval(_down(midpoint-radius),_up(midpoint+radius)).checked()

    def apply(self,x,transpose=False):
        x = x.checked()
        # Midpoint plus a rigorously outward radius needs only two local
        # dot products rather than two independent interval endpoint pairs.
        # Choosing midpoint zero for tiny values preserves the enclosure.
        if np.array_equal(x.lo,x.hi) and not np.any((x.lo!=0.)&(np.abs(x.lo)<_MIN)):
            return self._point(x.lo,transpose)
        mid = x.lo*.5+x.hi*.5
        mid = np.where(np.abs(mid)<_MIN,0.,mid)
        rad = np.maximum(_up(mid-x.lo),_up(x.hi-mid))
        rad = np.maximum(rad,0.)
        rad = np.where((rad!=0.)&(rad<_MIN),_MIN,rad)
        center = self._point(mid,transpose)
        radius = self._point(rad,transpose).hi
        return Interval(_down(center.lo-radius),_up(center.hi+radius)).checked()


class CertifiedRidgeBounds:
    """Exact-objective validation RMSE intervals for approximate primal/dual solves."""

    def __init__(self,left,right,order,y,y_valid,*,train_operator=None,valid_operator=None):
        self.train = VerifiedTable(left,order,operator=train_operator)
        self.valid = VerifiedTable(right,order,operator=valid_operator)
        if self.train.operator.shape[1]!=self.valid.operator.shape[1]:
            raise CertificateUnavailable("inconsistent table widths")
        self.y = Interval.point(y).checked()
        self.y_valid = Interval.point(y_valid).checked()
        self.mean = self.y.mean()
        self.centered_y = self.y-self.mean
        # RMS centered validation row norm via triangle and Jensen.
        self.row_rms = float(_up(self.train.row_rms_upper+self.valid.row_rms_upper))

    def _score(self,w,training_prediction):
        predicted = self.valid.apply(w)+self.mean-training_prediction.mean()
        return (predicted-self.y_valid).rms()

    def _expand(self,score,residual,alpha,dual):
        if not np.isfinite(alpha) or alpha<=0:
            raise CertificateUnavailable("invalid ridge shift")
        denom = float(_down(2.*Interval.point(alpha).sqrt().lo)) if dual else alpha
        if denom<=0:
            raise CertificateUnavailable("invalid error-bound denominator")
        radius = _up(_up(self.row_rms*residual.norm().hi)/denom)
        result = Interval(np.maximum(0.,_down(score.lo-radius)),
                          _up(score.hi+radius)).checked()
        return float(result.lo),float(result.hi)

    def _primal_state(self,coef,alpha):
        if not np.isfinite(alpha) or alpha<=0:
            raise CertificateUnavailable("invalid ridge shift")
        w = Interval.point(coef).checked()
        pred = self.train.apply(w)
        centered = pred-pred.mean()
        error = centered-self.centered_y
        # H is an exact orthogonal projection. Recenter the residual
        # before applying the uncentered table adjoint.
        residual = self.train.apply(error-error.mean(),transpose=True)+w.positive_scale(alpha)
        return w,pred,residual

    def primal(self,coef,alpha):
        w,pred,residual = self._primal_state(coef,alpha)
        return self._expand(self._score(w,pred),residual,alpha,False)

    def refit_error(self,coef,intercept,alpha):
        """Enclose error of the returned coefficients and intercept.

        Uses only training rows, O(n+p) work vectors and local supports.
        The exact optimum has an unpenalized intercept.
        """
        _,pred,residual = self._primal_state(coef,alpha)
        residual_upper = float(residual.norm().hi)
        coef_upper = float(_up(residual_upper/alpha))
        own_intercept = self.mean-pred.mean()
        delta = own_intercept-Interval.point(intercept)
        intercept_upper = float(_up(
            max(abs(float(delta.lo)),abs(float(delta.hi)))+
            _up(self.train.row_rms_upper*coef_upper)))
        if not np.isfinite(coef_upper) or not np.isfinite(intercept_upper):
            raise CertificateUnavailable("nonfinite refit error")
        return {"normal_residual_upper":residual_upper,
                "coefficient_l2_error_upper":coef_upper,
                "intercept_abs_error_upper":intercept_upper}

    def dual(self,solution,alpha):
        x = Interval.point(solution).checked()
        w = self.train.apply(x-x.mean(),transpose=True)
        pred = self.train.apply(w)
        residual = pred-pred.mean()+x.positive_scale(alpha)-self.centered_y
        return self._expand(self._score(w,pred),residual,alpha,True)


class CertifiedGramBounds:
    """Fast dual residual certificate from a checked native nonnegative Gram.

    Both K and cross must come from the checked native kernel on exactly
    the supplied canonical spline supports. This is an internal contract;
    no external arbitrary matrix is accepted by the estimator.
    """

    def __init__(self,left,right,order,y,y_valid,K,cross):
        from .cerm_training_core_runtime import load_native_training_core
        self.core = load_native_training_core()
        if not self.core.interpolated_binary64_ok():
            raise CertificateUnavailable("binary64 environment unavailable")
        # Restrict the fast proof to normal products in the kernel recurrence.
        # The existing local-table proof covers wider exponents.
        if not 1<=order<=3 or len(left)!=len(right) or not 1<=len(left)<=12:
            raise CertificateUnavailable("unsupported Gram certificate layout")
        slots = 1
        for part in (*left,*right):
            if not part.has_canonical_format or not np.isfinite(part.data).all():
                raise CertificateUnavailable("noncanonical Gram basis")
            v = part.data[part.data!=0.]
            if np.any(v<2.**-140) or np.any(v>2.):
                raise CertificateUnavailable("Gram basis exponent budget")
            slots = max(slots,int(np.diff(part.indptr).max(initial=0)))
        if slots>32:
            raise CertificateUnavailable("Gram support budget")
        self.K = self._matrix(K)
        self.cross = self._matrix(cross)
        n = len(y)
        if self.K.shape!=(n,n) or self.cross.shape!=(len(y_valid),n):
            raise CertificateUnavailable("Gram certificate shape mismatch")
        # Nonnegative sums/products: every expanded monomial's rounding
        # factors occur along at most 3 univariate paths (<=slots+1 each),
        # at most 3 elementary-symmetric recurrences (<=2*d+2 each),
        # and final weighted sum. The following integer budget dominates.
        self.kernel_steps = 8*(len(left)+slots+4)
        self.y = Interval.point(y).checked()
        self.mean = self.y.mean()
        self.centered_y = self.y-self.mean
        self.y_valid = Interval.point(y_valid).checked()
        # A loose but cheap row-norm bound is enough for accurate proposals.
        # Compute the same outward squared-norm recurrence as VerifiedTable,
        # without constructing candidate table operators.
        self.row_rms = float(_up(self._row_norm(left,order)+self._row_norm(right,order)))
        self.K_one = self._row_sum_bound(self.K)
        self.cross_one = self._row_sum_bound(self.cross)

    def _row_sum_bound(self,K):
        # The exact nonnegative entry is <= rounded entry*(1+8ku).
        # A uniform row-sum bound avoids an additional dense dot. The
        # centering correction is normally tiny (the dual is near centered),
        # and this wider bound remains safe even for arbitrary vectors.
        factor = _up(1.+8*self.kernel_steps*_U)
        upper = _up(_up(float(K.max())*factor)*K.shape[1])
        return Interval(np.zeros(K.shape[0]),np.full(K.shape[0],upper)).checked()

    @staticmethod
    def _matrix(K):
        K = np.ascontiguousarray(K,dtype=np.float64)
        if (K.ndim!=2 or not np.isfinite(K).all() or np.any(K<0.)
                or np.any(K>2.**30) or np.any((K!=0.)&(K<2.**-600))
                or max(K.shape)>2**24):
            raise CertificateUnavailable("Gram dot exponent/size budget")
        return K

    @staticmethod
    def _row_norm(parts,order):
        g = []
        for part in parts:
            # Each row has at most 32 entries. Dense positive reduction with
            # explicit outward steps keeps this independent of BLAS.
            w = part.toarray()
            total = np.zeros(len(w))
            for column in w.T:
                total = _up(total+_up(column*column))
            g.append(total)
        acc = [np.zeros_like(g[0]) for _ in range(order)]
        for j,x in enumerate(g):
            for k in range(min(j+1,order)-1,0,-1):
                acc[k] = _up(acc[k]+_up(acc[k-1]*x))
            acc[0] = _up(acc[0]+x)
        total = acc[0]
        for k in range(1,order):
            total = _up(total+_up(acc[k]/(k*k)))
        return float(Interval(np.zeros_like(total),total).mean().sqrt().hi)

    def _point(self,K,x):
        x = np.asarray(x,dtype=np.float64)
        if (not np.isfinite(x).all() or np.any(np.abs(x)>_MAX)
                or np.any((x!=0.)&(np.abs(x)<_MIN))):
            raise CertificateUnavailable("Gram vector exponent budget")
        try:
            midpoint,absolute = self.core.interpolated_dense_dot_abs(K,x)
        except TrainingCoreUnavailable as exc:
            raise CertificateUnavailable("verified Gram dot unavailable") from exc
        if (not np.isfinite(midpoint).all() or not np.isfinite(absolute).all()
                or np.any(absolute<0.)):
            raise CertificateUnavailable("invalid verified dense dot")
        # Native kernel recurrence has no negative terms: entrywise relative
        # error <= gamma_kernel_steps. Dense dot then adds <=m+1 roundings.
        # All nonzero dot products are >=2^-800, their dyadic lattice (with
        # FMA) no finer than 2^-904, so no underflow; upper exponents bounded.
        # Composing both errors and converting exact absolute sum to the
        # computed one is dominated by this deliberately loose dyadic radius.
        factor = 8*(K.shape[1]+self.kernel_steps+8)*_U
        radius = _up(factor*absolute)
        return Interval(_down(midpoint-radius),_up(midpoint+radius)).checked()

    def dual(self,solution,alpha):
        x = Interval.point(solution).checked()
        if not np.isfinite(alpha) or alpha<=0:
            raise CertificateUnavailable("invalid ridge shift")
        mean_x = x.mean()
        pred = self._point(self.K,x.lo)-self.K_one.multiply(mean_x)
        valid = self._point(self.cross,x.lo)-self.cross_one.multiply(mean_x)
        mean_pred = pred.mean()
        residual = pred-mean_pred+x.positive_scale(alpha)-self.centered_y
        score = (valid+self.mean-mean_pred-self.y_valid).rms()
        denom = float(_down(2.*Interval.point(alpha).sqrt().lo))
        if denom<=0:
            raise CertificateUnavailable("invalid ridge denominator")
        radius = _up(_up(self.row_rms*residual.norm().hi)/denom)
        result = Interval(np.maximum(0.,_down(score.lo-radius)),
                          _up(score.hi+radius)).checked()
        return float(result.lo),float(result.hi)
