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


@pytest.mark.parametrize("order",[1,2,3])
def test_checked_inverted_kernel_and_gram_certificate_exact(order):
    from cerm._internal.cerm_interpolated_certificate import CertifiedGramBounds
    from cerm._internal.cerm_interpolated_operator import native_kernel_orders

    _native_required()
    # Include absent validation states, zero supports, fractional weights,
    # and non-dyadic decimal inputs interpreted as exact binary64.
    rng = np.random.default_rng(202)
    left = [sparse.csr_matrix(v) for v in (
        [[.1,.9,0],[.3,.7,0],[0,0,1],[0,0,0],[.4,.6,0]],
        [[.3,.7],[.7,.3],[0,1],[.4,.6],[.9,.1]],
        [[.8,.2],[.2,.8],[.5,.5],[.9,.1],[0,1]],
    )]
    right = [sparse.csr_matrix(v) for v in (
        [[.9,.1,0],[.5,.5,0],[0,0,0]],
        [[0,1],[.3,.7],[.6,.4]],
        [[.2,.8],[.4,.6],[.5,.5]],
    )]
    K = native_kernel_orders(left,left,order,3,checked=True)
    C = native_kernel_orders(right,left,order,3,checked=True)
    if K is None or C is None:
        pytest.skip("checked inverted kernel unavailable")
    A,B = _exact_design(left,order),_exact_design(right,order)
    y,yv = rng.normal(size=len(A)),rng.normal(size=len(B))
    cert = CertifiedGramBounds(left,right,order,y,yv,K[-1],C[-1])
    # Every native Gram entry meets the claimed entrywise error budget.
    u = Fraction(1,2**53)
    for rows,native in ((A,K[-1]),(B,C[-1])):
        for i,a in enumerate(rows):
            for j,b in enumerate(A):
                exact = _dot(a,b)
                rounded = _f(native[i,j])
                assert abs(exact-rounded) <= 8*cert.kernel_steps*u*rounded
    for alpha in (.001,.1,1.):
        squared = _exact_rmse_squared(A,B,list(map(_f,y)),list(map(_f,yv)),_f(alpha))
        Af = np.array(A,dtype=float)
        centered = Af-Af.mean(axis=0)
        dual = np.linalg.solve(centered@centered.T+alpha*np.eye(len(y)),y-y.mean())
        for x in (dual,dual+rng.normal(scale=.2,size=dual.shape),dual+1.):
            low,high = cert.dual(x,alpha)
            assert _f(low)**2<=squared<=_f(high)**2


@pytest.mark.parametrize("solver",["certified_fast","certified_fast_krylov"])
def test_fast_verified_modes_match_reference(solver):
    _native_required()
    rng = np.random.default_rng(86)
    X = rng.uniform(-1,1,(170,3))
    y = X[:,0]*X[:,1]+X[:,2]**2+.08*rng.normal(size=len(X))
    full = InterpolatedStateRegressor(random_state=17,kernel_backend="native").fit(X,y)
    model = InterpolatedStateRegressor(random_state=17,solver=solver,
                                       kernel_backend="native",native_threads=2).fit(X,y)
    info = model.screening_diagnostics_
    assert model.selection_[2:]==full.selection_[2:]
    np.testing.assert_allclose(model.predict(X),full.predict(X),atol=1e-9,rtol=0)
    assert info["fast_gram_certificates"]>0
    assert info["winner_certified"]
    assert len(model.certificate_bounds_)==full.full_search_evaluations_
    assert info["screened"]+model.selection_evaluations_==full.full_search_evaluations_
    if solver=="certified_fast":
        assert info["proposal_solves"]>0
        assert info["duplicate_residual_checks_avoided"]>0
        assert info["certified_excluded_after_solve"]>0
        assert info["certified_pruned"]==0
    else:
        assert info["proposal_solves"]==0
        assert info["certified_pruned"]>0


def test_fast_tie_uses_guarded_full_grid():
    _native_required()
    rng = np.random.default_rng(123)
    X = rng.normal(size=(90,3))
    y = np.full(len(X),5.)
    model = InterpolatedStateRegressor(solver="certified_fast",kernel_backend="native").fit(X,y)
    assert not model.screening_diagnostics_["winner_certified"]
    assert model.screening_diagnostics_["fallback_full_grid"]
    assert model.selection_evaluations_==model.full_search_evaluations_
    np.testing.assert_allclose(model.predict(X),y,atol=1e-12,rtol=0)


def test_unsupported_fast_gram_exponent_uses_local_certificate():
    from cerm._internal.cerm_interpolated_certificate import CertifiedGramBounds
    from cerm._internal.cerm_interpolated_operator import native_kernel_orders

    _native_required()
    left = [sparse.csr_matrix([[2.**-190,1.],[.3,.7]])]
    K = native_kernel_orders(left,left,1,1,checked=True)
    if K is None:
        pytest.skip("checked inverted kernel unavailable")
    y = np.array([0.,1.])
    with pytest.raises(CertificateUnavailable,match="exponent"):
        CertifiedGramBounds(left,left,1,y,y,K[-1],K[-1])
    local = CertifiedRidgeBounds(left,left,1,y,y)
    low,high = local.dual(np.array([-.1,.1]),.1)
    assert 0<=low<=high<np.inf


def test_fast_mode_fails_open_without_verified_native_arithmetic(monkeypatch):
    rng = np.random.default_rng(9)
    X = rng.normal(size=(70,3))
    y = X[:,0]+.1*rng.normal(size=len(X))
    monkeypatch.setattr(NativeTrainingCore,"interpolated_binary64_ok",lambda self:False)
    model = InterpolatedStateRegressor(solver="certified_fast",kernel_backend="native").fit(X,y)
    info = model.screening_diagnostics_
    assert info["fast_gram_certificates"]==0
    assert info["screened"]==0
    assert not info["winner_certified"]
    assert model.selection_evaluations_==model.full_search_evaluations_


def test_implicit_refit_error_encloses_exact_coefficients_and_intercept():
    from cerm._internal.cerm_interpolated_operator import TensorTableOperator

    _native_required()
    rng = np.random.default_rng(21)
    parts = [sparse.csr_matrix(rng.integers(0,9,(6,2))/8.) for _ in range(3)]
    A = _exact_design(parts,3)
    n = len(A)
    y = rng.normal(size=n)
    yf = list(map(_f,y))
    mu = [sum(col,Fraction(0))/n for col in _transpose(A)]
    Ac = [[a-m for a,m in zip(row,mu)] for row in A]
    ymean = sum(yf,Fraction(0))/n
    op = TensorTableOperator(parts,3)
    cert = CertifiedRidgeBounds(parts,parts,3,y,y,train_operator=op,valid_operator=op)
    assert cert.train.operator is cert.valid.operator is op
    alpha = .1
    gram = [[_dot(a,b)+(_f(alpha) if i==j else 0)
             for j,b in enumerate(Ac)] for i,a in enumerate(Ac)]
    dual = _solve(gram,[v-ymean for v in yf])
    exact = [_dot(col,dual) for col in _transpose(Ac)]
    intercept = ymean-_dot(mu,exact)
    coef = np.asarray(exact,dtype=float)+rng.normal(scale=.001,size=len(exact))
    b = float(intercept)+.01
    bounds = cert.refit_error(coef,b,alpha)
    diff = [a-_f(c) for a,c in zip(exact,coef)]
    assert _dot(diff,diff)<=_f(bounds["coefficient_l2_error_upper"])**2
    assert abs(intercept-_f(b))<=_f(bounds["intercept_abs_error_upper"])


def test_matrix_free_certificate_covers_full_grid_and_refit(monkeypatch):
    from cerm._internal import cerm_interpolated_regression as module

    _native_required()
    rng = np.random.default_rng(61)
    X = rng.uniform(-1,1,(150,2))
    y = 4*X[:,0]*X[:,1]+.05*rng.normal(size=len(X))
    ref = InterpolatedStateRegressor(max_order=2).fit(X,y)
    monkeypatch.setattr(module,"_DENSE_SYSTEM_LIMIT",20)
    m = InterpolatedStateRegressor(max_order=2,large_solver="matrix_free",
                                  solver="certified",kernel_backend="native").fit(X,y)
    d = m.screening_diagnostics_
    assert m.selection_solver_counts_["matrix_free"]>0
    assert d["matrix_free_certified_intervals"]>0
    assert d["matrix_free_certified_pruned"]>0
    assert d["winner_certified"]
    assert len(m.certificate_bounds_)==m.full_search_evaluations_
    assert m.selection_evaluations_+d["screened"]==m.full_search_evaluations_
    assert m.selection_[2:]==ref.selection_[2:]
    for score,_,knots,degree,order,alpha in ref.selection_rows_:
        lo,hi = m.certificate_bounds_[knots,degree,order,alpha]
        assert lo-1e-8<=score<=hi+1e-8
    assert m.matrix_free_refit_
    assert m.refit_certificate_ is not None
    assert m.refit_certificate_["coefficient_l2_error_upper"]>=0
    np.testing.assert_allclose(m.predict(X),ref.predict(X),atol=2e-5,rtol=0)


def test_matrix_free_screen_callback_skips_only_rejected_shift():
    from cerm._internal.cerm_interpolated_operator import TensorTableOperator,matrix_free_ridge_path

    rng = np.random.default_rng(14)
    parts = [sparse.csr_matrix(rng.uniform(0,1,(40,3))) for _ in range(2)]
    op = TensorTableOperator(parts,2)
    y = rng.normal(size=40)
    seen = []
    def screen(alpha,coef):
        seen.append(alpha)
        return alpha==.1
    result = list(matrix_free_ridge_path(op,y,(.1,1.),screen=screen))
    assert seen==[.1,1.]
    assert result[0][0] is None and result[0][2]["solver"]=="certified_screened"
    assert np.isfinite(result[1][0]).all()


def test_matrix_free_missing_certificate_fails_open(monkeypatch):
    from cerm._internal import cerm_interpolated_regression as module

    rng = np.random.default_rng(51)
    X = rng.normal(size=(90,2))
    y = X[:,0]*X[:,1]+.05*rng.normal(size=len(X))
    monkeypatch.setattr(module,"_DENSE_SYSTEM_LIMIT",20)
    monkeypatch.setattr(NativeTrainingCore,"interpolated_binary64_ok",lambda self:False)
    m = InterpolatedStateRegressor(max_order=2,large_solver="matrix_free",
                                  solver="certified",kernel_backend="native").fit(X,y)
    assert m.selection_evaluations_==m.full_search_evaluations_
    assert m.screening_diagnostics_["matrix_free_certified_pruned"]==0
    assert not m.screening_diagnostics_["winner_certified"]
    assert m.refit_certificate_ is None


@pytest.mark.parametrize("n,m",[(7,1),(11,7),(8,32),(3,35)])
def test_simd_signed_absolute_dense_dot_exact_enclosure(n,m):
    _native_required()
    core = load_native_training_core()
    rng = np.random.default_rng(91)
    G = rng.uniform(0,2,(n,m))
    x = rng.normal(size=m)
    for simd in (False,True):
        dot,mass = core.interpolated_dense_dot_abs(G,x,simd=simd)
        for row,z,a in zip(G,dot,mass):
            exact = _dot(list(map(_f,row)),list(map(_f,x)))
            exact_abs = _dot(list(map(_f,row)),list(map(_f,np.abs(x))))
            radius = Fraction(8*(m+8),2**53)*_f(a)
            assert abs(_f(z)-exact)<=radius
            assert abs(_f(a)-exact_abs)<=radius


@pytest.mark.parametrize("order",[1,2,3])
def test_simd_checked_gram_matches_scalar(order):
    from cerm._internal.cerm_interpolated_regression import InterpolatedStateDesign
    from cerm._internal.cerm_interpolated_operator import native_kernel_orders

    _native_required()
    rng = np.random.default_rng(21)
    X = rng.normal(size=(41,4))
    V = rng.normal(size=(17,4))
    d = InterpolatedStateDesign(9,3,order).fit(X)
    left,right = d.feature_parts(X),d.feature_parts(V)
    for a,b in ((left,left),(right,left)):
        scalar = native_kernel_orders(a,b,order,3,checked=True,simd=False)
        simd = native_kernel_orders(a,b,order,3,checked=True,simd=True)
        np.testing.assert_allclose(scalar,simd,atol=2e-14,rtol=0)


def test_missing_simd_symbols_keep_scalar_native_paths(monkeypatch):
    from cerm._internal.cerm_interpolated_operator import native_kernel_orders
    from cerm._internal.cerm_interpolated_regression import InterpolatedStateDesign

    _native_required()
    core = load_native_training_core()
    rng = np.random.default_rng(31)
    X = rng.normal(size=(41,3))
    design = InterpolatedStateDesign(5,3,3).fit(X)
    parts = design.feature_parts(X)
    expected = native_kernel_orders(parts,parts,3,2,checked=True,simd=False)
    x = rng.normal(size=len(X))
    ref = core.interpolated_dense_dot_abs(expected[-1],x,simd=False)
    monkeypatch.setattr(core,"_interpolated_kernel_checked_simd",None)
    monkeypatch.setattr(core,"_interpolated_dense_dot_abs_simd",None)
    actual = native_kernel_orders(parts,parts,3,2,checked=True,simd=True)
    np.testing.assert_array_equal(expected,actual)
    for a,b in zip(ref,core.interpolated_dense_dot_abs(actual[-1],x,simd=True)):
        np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize("order",[1,2,3])
def test_directional_primal_dual_bounds_enclose_rational_optimum(order):
    from cerm._internal.cerm_interpolated_adaptive import DirectionalRidgeBounds
    from cerm._internal.cerm_interpolated_operator import TensorTableOperator

    _native_required()
    rng = np.random.default_rng(211)
    for _ in range(3):
        left = [sparse.csr_matrix(rng.integers(0,9,(6,2))/8.) for _ in range(3)]
        right = [sparse.csr_matrix(rng.integers(0,9,(4,2))/8.) for _ in range(3)]
        y,yv = rng.normal(size=6),rng.normal(size=4)
        A,B = TensorTableOperator(left,order),TensorTableOperator(right,order)
        cert = CertifiedRidgeBounds(left,right,order,y,yv,train_operator=A,valid_operator=B)
        goal = DirectionalRidgeBounds(cert)
        a,b = _exact_design(left,order),_exact_design(right,order)
        for alpha in (.001,.01,.1,1.):
            exact = _exact_rmse_squared(a,b,list(map(_f,y)),list(map(_f,yv)),_f(alpha))
            for dual,size in ((False,A.shape[1]),(True,A.shape[0])):
                x = rng.normal(size=size)
                bound,_ = goal.evaluate(x,alpha,dual)
                assert _f(bound[0])**2<=exact<=_f(bound[1])**2


def test_adaptive_matrix_free_complete_grid(monkeypatch):
    from cerm._internal import cerm_interpolated_regression as mod

    _native_required()
    rng = np.random.default_rng(61)
    X = rng.uniform(-1,1,(150,2))
    y = 4*X[:,0]*X[:,1]+.05*rng.normal(size=len(X))
    reference = InterpolatedStateRegressor(max_order=2).fit(X,y)
    monkeypatch.setattr(mod,"_DENSE_SYSTEM_LIMIT",20)
    model = InterpolatedStateRegressor(
        max_order=2,solver="certified_fast",large_solver="adaptive_matrix_free",
        kernel_backend="native",krylov_steps=96).fit(X,y)
    info = model.screening_diagnostics_
    assert info["adaptive_groups"]>0
    assert info["adaptive_pruned_before_fallback"]>0
    assert info["winner_certified"]
    assert not info["fallback_full_grid"]
    assert len(model.certificate_bounds_)==model.full_search_evaluations_
    assert model.selection_evaluations_+info["screened"]==model.full_search_evaluations_
    assert model.selection_[2:]==reference.selection_[2:]
    for score,_,knots,degree,order,alpha in reference.selection_rows_:
        lo,hi = model.certificate_bounds_[knots,degree,order,alpha]
        assert lo-1e-8<=score<=hi+1e-8
    assert model.matrix_free_refit_ and model.refit_certificate_ is not None
    np.testing.assert_allclose(model.predict(X),reference.predict(X),atol=2e-5,rtol=0)


@pytest.mark.parametrize("unavailable",[False,True])
def test_adaptive_unresolved_selection_repeats_full_grid(monkeypatch,unavailable):
    from cerm._internal import cerm_interpolated_regression as mod

    rng = np.random.default_rng(17)
    X = rng.normal(size=(48,2))
    y = np.ones(len(X)) if not unavailable else X[:,0]+.1*rng.normal(size=len(X))
    monkeypatch.setattr(mod,"_DENSE_SYSTEM_LIMIT",12)
    if unavailable:
        monkeypatch.setattr(NativeTrainingCore,"interpolated_binary64_ok",lambda self:False)
    else:
        _native_required()
    ref = InterpolatedStateRegressor(max_order=2,large_solver="matrix_free",
                                      kernel_backend="native").fit(X,y)
    m = InterpolatedStateRegressor(max_order=2,solver="certified",
        large_solver="adaptive_matrix_free",kernel_backend="native",krylov_steps=16).fit(X,y)
    assert m.screening_diagnostics_["fallback_full_grid"]
    assert not m.screening_diagnostics_["winner_certified"]
    assert m.adaptive_attempt_ is not None
    assert m.selection_evaluations_==m.full_search_evaluations_
    assert m.selection_[2:]==ref.selection_[2:]
    np.testing.assert_allclose(m.predict(X),ref.predict(X),atol=1e-8,rtol=0)


def test_adaptive_requires_certified_solver():
    X = np.arange(120.).reshape(60,2)
    with pytest.raises(ValueError,match="requires a certified solver"):
        InterpolatedStateRegressor(large_solver="adaptive_matrix_free").fit(X,X[:,0])


def test_adaptive_mode_small_dense_tie_does_not_require_adaptive_group():
    _native_required()
    rng = np.random.default_rng(19)
    X = rng.normal(size=(70,3))
    y = np.ones(len(X))
    m = InterpolatedStateRegressor(solver="certified_fast",kernel_backend="native",
                                  large_solver="adaptive_matrix_free").fit(X,y)
    assert not m.screening_diagnostics_["winner_certified"]
    assert m.screening_diagnostics_["fallback_full_grid"]
    np.testing.assert_allclose(m.predict(X),y,atol=1e-12,rtol=0)


def test_adaptive_contradiction_discards_attempt(monkeypatch):
    from cerm._internal import cerm_interpolated_regression as mod

    rng = np.random.default_rng(18)
    X = rng.normal(size=(50,2))
    y = X[:,0]*X[:,1]+.05*rng.normal(size=len(X))
    monkeypatch.setattr(mod,"_DENSE_SYSTEM_LIMIT",12)

    def contradictory(*args,**kwargs):
        raise CertificateUnavailable("contradictory test bounds")

    monkeypatch.setattr(mod,"adaptive_matrix_free_scores",contradictory)
    model = InterpolatedStateRegressor(
        solver="certified",large_solver="adaptive_matrix_free",
        kernel_backend="native",max_order=2).fit(X,y)
    assert model.screening_diagnostics_["fallback_full_grid"]
    assert not model.screening_diagnostics_["winner_certified"]
    assert model.adaptive_attempt_["screening"]["adaptive_groups"]>0
    assert model.selection_evaluations_==model.full_search_evaluations_


def test_adaptive_refit_matches_direct_ridge_and_checks_actual_residual():
    from cerm._internal.cerm_interpolated_adaptive import adaptive_matrix_free_refit
    from cerm._internal.cerm_interpolated_operator import TensorTableOperator
    from cerm._internal.cerm_interpolated_regression import InterpolatedStateDesign

    _native_required()
    rng = np.random.default_rng(109)
    X = rng.uniform(-1,1,(120,4))
    y = rng.normal(size=len(X))
    d = InterpolatedStateDesign(5,3,2).fit(X)
    parts = d.feature_parts(X)
    A = d.transform(X)
    op = TensorTableOperator(parts,2)
    w,b,stats = adaptive_matrix_free_refit(op,y,.01,steps=48)
    dense = A.toarray()
    D = dense-dense.mean(axis=0)
    exact = D.T@np.linalg.solve(D@D.T+.01*np.eye(len(y)),y-y.mean())
    np.testing.assert_allclose(w,exact,atol=2e-5,rtol=0)
    np.testing.assert_allclose(op@w+b,dense@exact+y.mean()-dense.mean(axis=0)@exact,
                               atol=2e-5,rtol=0)
    r = D.T@(D@w-(y-y.mean()))+.01*w
    assert np.linalg.norm(r)<=1e-7*max(1.,np.linalg.norm(D.T@(y-y.mean())))
    assert np.isfinite(stats["normal_residual"])
