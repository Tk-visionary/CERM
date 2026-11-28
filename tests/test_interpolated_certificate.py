"""Exact rational checks of the outward binary64 screening certificates."""

from fractions import Fraction
from itertools import combinations, product
import numpy as np
import pytest
from scipy import sparse

from cerm._internal.cerm_interpolated_certificate import (
    CertificateUnavailable, CertifiedRidgeBounds, Interval, VerifiedTable,
)
from cerm._internal.cerm_interpolated_regression import (
    InterpolatedStateRegressor, _ALPHAS,
)
from cerm._internal.cerm_training_core_runtime import (
    NativeTrainingCore, TrainingCoreUnavailable, load_native_training_core,
)


def _f(x):
    return Fraction.from_float(float(x))


def _native_required():
    try:
        core = load_native_training_core()
    except (TrainingCoreUnavailable,OSError) as exc:
        pytest.skip(str(exc))
    if not core.interpolated_binary64_ok():
        pytest.skip("verified binary64 native extension unavailable")


def _exact_design(parts,order):
    dense = [p.toarray() for p in parts]
    rows = []
    for i in range(len(dense[0])):
        row = []
        for k in range(1,order+1):
            for js in combinations(range(len(parts)),k):
                for states in product(*(range(dense[j].shape[1]) for j in js)):
                    value = Fraction(1,max(1,k-1))
                    for j,state in zip(js,states):
                        value *= _f(dense[j][i,state])
                    row.append(value)
        rows.append(row)
    return rows


def _dot(a,b):
    return sum((x*y for x,y in zip(a,b)),Fraction(0))


def _transpose(A):
    return list(zip(*A))


def _solve(A,b):
    """Exact Gauss-Jordan solve on small rational SPD systems."""
    M = [list(row)+[v] for row,v in zip(A,b)]
    n = len(M)
    for j in range(n):
        pivot = next(i for i in range(j,n) if M[i][j])
        M[j],M[pivot] = M[pivot],M[j]
        scale = M[j][j]
        M[j] = [v/scale for v in M[j]]
        for i in range(n):
            if i==j:
                continue
            scale = M[i][j]
            M[i] = [a-scale*b for a,b in zip(M[i],M[j])]
    return [row[-1] for row in M]


def _exact_rmse_squared(A,B,y,yv,alpha):
    n = len(A)
    mean = [sum(col,Fraction(0))/n for col in _transpose(A)]
    centered = [[a-m for a,m in zip(row,mean)] for row in A]
    ymean = sum(y,Fraction(0))/n
    gram = [[_dot(a,b)+(alpha if i==j else 0)
             for j,b in enumerate(centered)] for i,a in enumerate(centered)]
    dual = _solve(gram,[v-ymean for v in y])
    coef = [_dot(col,dual) for col in _transpose(centered)]
    error = [_dot([a-m for a,m in zip(row,mean)],coef)+ymean-v
             for row,v in zip(B,yv)]
    return _dot(error,error)/len(error)


def test_outward_arithmetic_and_square_root_exact_rational():
    lo = np.array([-1.1,0.,1e-100,2.**-1074])
    hi = np.array([-1.,.3,2e-100,2.**-1074])
    a = Interval(lo,hi)
    for result,values in (
        (a.total(),(sum(map(_f,lo)),sum(map(_f,hi)))),
        (a.mean(),(sum(map(_f,lo))/4,sum(map(_f,hi))/4)),
    ):
        assert _f(result.lo)<=values[0]<=values[1]<=_f(result.hi)
    positive = Interval.point(np.array([0.,2.**-1074,.1,2.]))
    root = positive.sqrt()
    for low,x,high in zip(root.lo,positive.lo,root.hi):
        assert _f(low)**2<=_f(x)<=_f(high)**2


@pytest.mark.parametrize("order",[1,2,3])
def test_native_verified_dots_enclose_exact_tensor_products(order):
    _native_required()
    parts = [sparse.csr_matrix(v) for v in (
        [[.1,.9],[2.**-190,1.],[.4,.6]],
        [[.3,.7],[.7,.3],[0.,1.]],
        [[.8,.2],[.2,.8],[.5,.5]],
    )]
    A = _exact_design(parts,order)
    table = VerifiedTable(parts,order)
    rng = np.random.default_rng(11)
    for transpose in (False,True):
        exact = _transpose(A) if transpose else A
        x = rng.normal(size=len(exact[0]))
        x[0] = 2.**-205  # must be outward widened, not silently rounded away
        iv = Interval(np.nextafter(x,-np.inf),np.nextafter(x,np.inf))
        actual = table.apply(iv,transpose)
        for i,row in enumerate(exact):
            q = _dot(row,list(map(_f,x)))
            assert _f(actual.lo[i])<=q<=_f(actual.hi[i])
    row_norm = sum((_dot(a,a) for a in A),Fraction(0))/len(A)
    assert _f(table.row_rms_upper)**2>=row_norm


def test_ridge_bounds_contain_exact_rational_optimum():
    _native_required()
    rng = np.random.default_rng(44)
    left = [sparse.csr_matrix(rng.integers(0,9,(5,2))/8.) for _ in range(3)]
    right = [sparse.csr_matrix(rng.integers(0,9,(3,2))/8.) for _ in range(3)]
    y = rng.normal(size=5)
    yv = rng.normal(size=3)
    A,B = _exact_design(left,3),_exact_design(right,3)
    cert = CertifiedRidgeBounds(left,right,3,y,yv)
    for alpha in (.001,.1,1.):
        squared = _exact_rmse_squared(A,B,list(map(_f,y)),list(map(_f,yv)),_f(alpha))
        Af = np.array(A,dtype=float)
        centered = Af-Af.mean(axis=0)
        dual = np.linalg.solve(centered@centered.T+alpha*np.eye(len(y)),y-y.mean())
        primal = centered.T@dual
        for vector,method in (
            (dual,cert.dual),(primal,cert.primal),
            (dual+rng.normal(scale=.1,size=dual.shape),cert.dual),
            (primal+rng.normal(scale=.1,size=primal.shape),cert.primal),
        ):
            low,high = method(vector,alpha)
            assert _f(low)**2<=squared<=_f(high)**2


def test_certificate_unavailable_for_unbounded_weights():
    _native_required()
    with pytest.raises(CertificateUnavailable,match="exponent"):
        VerifiedTable([sparse.csr_matrix([[2.**-205,1.]])],1)
    with pytest.raises(CertificateUnavailable,match="sign"):
        VerifiedTable([sparse.csr_matrix([[-.1,1.]])],1)


def test_verified_screening_matches_full_grid_and_separates_winner():
    _native_required()
    rng = np.random.default_rng(86)
    X = rng.uniform(-1,1,(170,3))
    y = X[:,0]*X[:,1]+X[:,2]**2+.08*rng.normal(size=len(X))
    full = InterpolatedStateRegressor(random_state=17).fit(X,y)
    certified = InterpolatedStateRegressor(random_state=17,solver="certified",
                                           kernel_backend="native").fit(X,y)
    diag = certified.screening_diagnostics_
    assert certified.selection_[2:]==full.selection_[2:]
    np.testing.assert_allclose(certified.predict(X),full.predict(X),atol=1e-9,rtol=0)
    assert diag["certified_pruned"]>0
    assert diag["certified_pruned"]+certified.selection_evaluations_==full.full_search_evaluations_
    assert len(certified.certificate_bounds_)==full.full_search_evaluations_
    assert diag["winner_certified"]
    assert diag["winner_interval"][1]<diag["other_lower_bound"]


def test_rounding_unavailable_forces_full_grid(monkeypatch):
    rng = np.random.default_rng(9)
    X = rng.normal(size=(70,3))
    y = X[:,0]+.1*rng.normal(size=len(X))
    monkeypatch.setattr(NativeTrainingCore,"interpolated_binary64_ok",lambda self:False)
    full = InterpolatedStateRegressor().fit(X,y)
    model = InterpolatedStateRegressor(solver="certified").fit(X,y)
    assert model.selection_[2:]==full.selection_[2:]
    assert model.selection_evaluations_==model.full_search_evaluations_
    assert model.screening_diagnostics_["certified_pruned"]==0
    assert model.screening_diagnostics_["certificate_unavailable"]>0
    assert not model.screening_diagnostics_["winner_certified"]


def test_equal_scores_do_not_authorize_strict_winner():
    _native_required()
    X = np.ones((40,3))
    y = np.ones(len(X))*5.
    model = InterpolatedStateRegressor(solver="certified").fit(X,y)
    assert model.selection_evaluations_==model.full_search_evaluations_
    assert not model.screening_diagnostics_["winner_certified"]
    np.testing.assert_array_equal(model.predict(X),y)


def test_cholesky_mode_keeps_full_architecture_and_alpha_grid():
    rng = np.random.default_rng(19)
    X = rng.normal(size=(130,3))
    y = X[:,0]*X[:,1]+.2*rng.normal(size=len(X))
    direct = InterpolatedStateRegressor().fit(X,y)
    model = InterpolatedStateRegressor(solver="cholesky").fit(X,y)
    assert model.selection_[2:]==direct.selection_[2:]
    assert model.selection_evaluations_==model.full_search_evaluations_
    assert {r[-1] for r in model.selection_rows_}==set(_ALPHAS)
    np.testing.assert_allclose(model.predict(X),direct.predict(X),atol=1e-10,rtol=0)
