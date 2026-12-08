"""Loss-independent optimizer contract and exact structured moment algebra."""
import numpy as np
import pytest
from scipy.special import expit
from scipy.optimize import minimize
from scipy.linalg import block_diag
from threadpoolctl import threadpool_limits

from cerm._internal.structured.losses import LOGISTIC, SQUARED
from cerm._internal.structured.optimizers import (
    fit_coefficients,
    hessian,
    pcg,
    extend,
    solve_moments,
    solve_mixed_moments,
    solve_partitioned,
    penalized_value,
)
from cerm._internal.structured.linear_algebra import chol


@pytest.mark.parametrize("loss", [SQUARED, LOGISTIC])
def test_loss_derivatives(loss):
    rng = np.random.default_rng(198)
    f = rng.normal(size=32)
    y = rng.integers(0, 2, size=32).astype(float)
    eps = 1e-5
    r, w = loss.newton_terms(y, f)
    # The interface's score is MINUS the derivative.
    fd = (loss.pointwise(y, f + eps) - loss.pointwise(y, f - eps)) / (2 * eps)
    np.testing.assert_allclose(-r, fd, atol=1e-9)
    dw = (loss.newton_terms(y, f - eps)[0] -
          loss.newton_terms(y, f + eps)[0]) / (2 * eps)
    np.testing.assert_allclose(w, dw, atol=1e-9)
    assert loss.value(y, f) == np.sum(loss.pointwise(y, f))


def test_binary_extreme_logits_and_legacy_histogram_curvature():
    f = np.array([-1000., -100., 0., 100., 1000.])
    y = np.array([1., 0., 1., 0., 1.])
    r, w = LOGISTIC.newton_terms(y, f)
    assert np.isfinite(LOGISTIC.pointwise(y, f)).all()
    assert np.isfinite(r).all() and np.isfinite(w).all()
    assert (w >= 0).all()
    assert w[3] > 0  # stable tail curvature, unlike p*(1-p)
    rh, wh = LOGISTIC.histogram_terms(y, f)
    np.testing.assert_array_equal(rh, y-expit(f))
    np.testing.assert_array_equal(wh, expit(f)*(1-expit(f)))


def data():
    rng = np.random.default_rng(19811)
    A = np.c_[np.ones(160), rng.normal(size=(160, 16))]
    beta = rng.normal(size=A.shape[1]) / 4
    pen = np.full(A.shape[1], .5)
    pen[0] = 1e-6
    return rng, A, beta, pen


class PoissonProbe:
    """A test-only loss backend; no production Poisson estimator."""
    def pointwise(self, y, f):
        return np.exp(f) - y*f

    def value(self, y, f):
        return float(self.pointwise(y, f).sum())

    def initial_intercept(self, y):
        return np.log(max(float(y.mean()), 1e-8))

    def response(self, f):
        return np.exp(f)

    def newton_terms(self, y, f):
        mu = self.response(f)
        return y-mu, mu


@pytest.mark.parametrize("loss", [SQUARED, LOGISTIC, PoissonProbe()])
@pytest.mark.parametrize("solver", ["auto", "newton", "direct"])
def test_coefficient_solver_against_independent_bfgs(loss, solver):
    rng, A, beta, pen = data()
    if loss is SQUARED:
        y = A@beta + rng.normal(size=len(A))
    elif loss is LOGISTIC:
        y = rng.binomial(1, expit(A@beta)).astype(float)
    else:
        y = rng.poisson(np.exp(A@beta)).astype(float)
    with threadpool_limits(limits=1):
        stats = {}
        state = {}
        b = fit_coefficients(loss, A, y, pen, solver=solver, stats=stats, state=state)
        def fun(b):
            f = A@b
            r, _ = loss.newton_terms(y, f)
            return penalized_value(loss, y, f, b, pen), -A.T@r+pen*b
        ref = minimize(fun, np.zeros(A.shape[1]), jac=True, method="BFGS",
                       options={"gtol": 1e-8})
        val, grad = fun(b)
        np.testing.assert_allclose(val, ref.fun, atol=1e-9, rtol=1e-11)
        assert np.max(abs(grad)) < 1e-6
        np.testing.assert_allclose(A@b, A@ref.x, atol=1e-6, rtol=1e-6)


def test_moments_partition_and_mixture():
    rng, A, beta, pen = data()
    y = A@beta + rng.normal(size=len(A))
    H, h = A.T@A, A.T@y
    np.testing.assert_allclose(
        solve_moments(H, h, pen), np.linalg.solve(H+np.diag(pen), h), atol=1e-12)
    # Disjoint local blocks; preserve original root and local penalties.
    B = np.zeros((len(A), 3))
    C = np.zeros((len(A), 4))
    B[:80] = rng.normal(size=(80, 3))
    C[80:] = rng.normal(size=(80, 4))
    regs = [(A.T@Z, Z.T@Z, Z.T@y) for Z in (B, C)]
    z, u = solve_partitioned((H, h, y@y), regs, pen, .7)
    D = np.c_[A, B, C]
    pp = np.r_[pen, np.full(7, .7)]
    ref = np.linalg.solve(D.T@D+np.diag(pp), D.T@y)
    np.testing.assert_allclose(np.concatenate([z, *u]), ref, atol=1e-11)
    z, u = solve_partitioned((H,h,y@y), regs, pen, .7, mode="fixed")
    np.testing.assert_allclose(z, solve_moments(H,h,pen), atol=1e-12)
    for Z, v in zip((B,C), u):
        np.testing.assert_allclose(v, np.linalg.solve(Z.T@Z+.7*np.eye(Z.shape[1]),
                                                     Z.T@(y-A@z)), atol=1e-12)
    # Sampled-LOO criterion is a weighted mixture of normal equations,
    # not an instruction to reconstruct an augmented row design.
    V = A + .1*rng.normal(size=A.shape)
    t = y + rng.normal(size=len(y))
    for eta in (0., .5, 1.):
        b = solve_mixed_moments(H,h,V.T@V,V.T@t,pen,eta)
        AA = np.r_[np.sqrt(1-eta)*A, np.sqrt(eta)*V]
        yy = np.r_[np.sqrt(1-eta)*y, np.sqrt(eta)*t]
        np.testing.assert_allclose(b, fit_coefficients(SQUARED,AA,yy,pen), atol=1e-12)


def test_hessian_pcg_and_extension():
    rng, A, beta, pen = data()
    _, w = LOGISTIC.newton_terms(np.zeros(len(A)), A@beta)
    H = hessian(A,w,pen)
    np.testing.assert_allclose(H,A.T@(w[:,None]*A)+np.diag(pen),atol=1e-11)
    L = chol(H)
    g = rng.normal(size=A.shape[1])
    z, _, ok = pcg(A,w,pen,g,L)
    assert ok
    np.testing.assert_allclose(z,np.linalg.solve(H,g),atol=1e-11)
    z = rng.normal(size=len(A))
    c = A.T@(w*z)
    d = float((w*z)@z+.5)
    LL = extend(L,c,d)
    np.testing.assert_allclose(LL@LL.T,hessian(np.c_[A,z],w,np.r_[pen,.5]),atol=1e-11)


def test_explicit_unsupported_solver_routes():
    _, A, _, pen = data()
    y = np.zeros(len(A))
    with pytest.raises(ValueError,match="Quadratic"):
        fit_coefficients(LOGISTIC,A,y,pen,solver="quadratic")
    with pytest.raises(ValueError,match="Unknown"):
        fit_coefficients(SQUARED,A,y,pen,solver="missing")
    with pytest.raises(ValueError,match="one-dimensional"):
        fit_coefficients(LOGISTIC,A,np.c_[y,y],pen)
    with pytest.raises(ValueError,match="Unknown"):
        solve_partitioned((A.T@A,A.T@y,y@y),[],pen,.5,mode="missing")
