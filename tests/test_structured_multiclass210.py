"""Independent objective, restricted optimization, and portable-span oracles."""
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from cerm import CERMClassifier, load_portable
from cerm._internal.structured.multiclass_head import (
    fit_contrast_softmax, fit_newton_softmax, softmax_terms,
)
from cerm._internal.structured.multiclass_basis import (
    conditional_fit, profile_geometry, compress, finish,
    LocalSpanBasis, kernels, normalized_design,
)
from cerm._internal.structured.regional import localcoords
from cerm._portable.primitives import eval_span


@pytest.mark.parametrize("weighted",[False,True])
@pytest.mark.parametrize("solver",[fit_contrast_softmax,fit_newton_softmax])
def test_multiclass_solver_matches_independent_objective(weighted,solver):
    rng=np.random.default_rng(21061)
    X=rng.normal(size=(320,6))
    A=np.c_[np.ones(len(X)),X,X[:,1]+X[:,2]*1e-8]
    P=softmax(X@rng.normal(size=(6,4)),axis=1)
    Y=np.eye(4)[[rng.choice(4,p=p) for p in P]]
    w=rng.uniform(.2,2.0,len(A)) if weighted else None
    mass=np.ones(len(A)) if w is None else w
    pen=np.full(A.shape[1],.5);pen[0]=1e-6
    start=rng.normal(size=(A.shape[1],Y.shape[1]))*.1
    def fun(x):
        b=x.reshape(start.shape);f=A@b
        v=float(mass@(logsumexp(f,axis=1)-np.sum(Y*f,axis=1))+
                .5*np.sum(pen[:,None]*b*b))
        g=A.T@(mass[:,None]*(softmax(f,axis=1)-Y))+pen[:,None]*b
        return v,g.ravel()
    with threadpool_limits(limits=1):
        b,diag=solver(A,Y,pen,start,w)
        oracle=minimize(fun,np.zeros(start.size),jac=True,method="BFGS",
                        options={"gtol":1e-9,"maxiter":2000})
        v,g=fun(b.ravel())
        assert diag["converged"]
        assert np.max(abs(g))<=1e-4
        np.testing.assert_allclose(v,oracle.fun,rtol=1e-10,atol=1e-8)
        np.testing.assert_allclose(b.sum(1),0.,atol=1e-9)
        assert b.flags.c_contiguous


def test_stable_terms_and_full_coupled_hessian_action():
    rng=np.random.default_rng(21062)
    F=rng.normal(size=(70,5))*60.;Y=np.eye(5)[rng.integers(0,5,len(F))]
    w=rng.uniform(.3,1.7,len(F));d=rng.normal(size=F.shape)
    v,r,P=softmax_terms(F,Y,w)
    np.testing.assert_allclose(v,w@(logsumexp(F,axis=1)-np.sum(Y*F,axis=1)),rtol=1e-13)
    np.testing.assert_allclose(r,w[:,None]*(softmax(F,axis=1)-Y),atol=1e-13)
    H=w[:,None]*P*(d-(P*d).sum(1,keepdims=True))
    ep=1e-4
    fd=(softmax_terms(F+ep*d,Y,w)[1]-softmax_terms(F-ep*d,Y,w)[1])/(2*ep)
    np.testing.assert_allclose(H,fd,atol=2e-9,rtol=2e-6)
    np.testing.assert_allclose(H.sum(1),0.,atol=1e-13)


def test_restricted_head_matches_full_objective_on_affine_subspace():
    rng=np.random.default_rng(21063)
    A=np.c_[np.ones(300),rng.normal(size=(300,6))]
    B=A[:60].copy()
    Y=np.eye(4)[rng.integers(0,4,len(A))]
    pp=np.full(A.shape[1],.5);pp[0]=1e-6
    beta,_=fit_newton_softmax(A,Y,pp)
    Z=rng.normal(size=(len(A),9));W=Z[:60].copy()
    U,_=np.linalg.qr(rng.normal(size=(9,3)))
    f,P=profile_geometry(A,beta,pp,Z)
    C=Z@U;D=W@U;P=P@U;eta=2.
    pred,b,ok,_=conditional_fit(A,B,Y,beta,pp,C,D,eta,f,P)
    assert ok
    np.testing.assert_allclose(pred,np.column_stack([B,D])@b,atol=1e-12)
    def fun(x):
        a=x.reshape(3,4);q=beta-P@a;F=A@q+C@a
        value=np.sum(logsumexp(F,axis=1)-np.sum(Y*F,axis=1))+.5*np.sum(pp[:,None]*q*q)+.5*eta*np.sum(a*a)
        g=(C-A@P).T@(softmax(F,axis=1)-Y)-P.T@(pp[:,None]*q)+eta*a
        return value,g.ravel()
    oracle=minimize(fun,np.zeros(12),jac=True,method="BFGS",options={"gtol":1e-9})
    v,g=fun(b[-3:].ravel())
    np.testing.assert_allclose(v,oracle.fun,rtol=1e-10,atol=1e-8)
    assert np.max(abs(g))<.005


def test_shared_span_compression_is_schur_direction_space():
    rng=np.random.default_rng(21064)
    n,p,q,k=300,8,30,4
    A=rng.normal(size=(n,p));Z=rng.normal(size=(n,q))
    r=rng.normal(size=(n,k));r-=r.mean(1,keepdims=True)
    h=rng.uniform(.03,.2,n);pen=np.full(p,.5);b=rng.normal(size=(p,k));eta=2.
    b-=b.mean(1,keepdims=True)
    U,s=compress(A,Z,r,h,pen,b,eta)
    D=np.column_stack([A,Z]);H=D.T@(h[:,None]*D)+np.diag(np.r_[pen,np.full(q,eta)])
    g=D.T@r;g[:p]-=pen[:,None]*b
    c=np.linalg.solve(H,g)[p:]
    np.testing.assert_allclose(U.T@U,np.eye(len(s)),atol=1e-12)
    _,singular,_=np.linalg.svd(c,full_matrices=False)
    np.testing.assert_allclose(s,singular[:len(s)],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(c-U@(U.T@c)),np.linalg.norm(singular[len(s):]),atol=1e-12)


@pytest.mark.parametrize("kind",["individual","compressed"])
def test_span_compiler_matches_existing_portable_instructions(kind):
    rng=np.random.default_rng(21065)
    X=rng.normal(size=(400,5));Y=np.eye(4)[rng.integers(0,4,len(X))]
    basis=LocalSpanBasis(21065);basis.fit_transform(X,Y)
    C=localcoords(basis.grammar.coords(X))
    specs,scales,Z=kernels(C,Y,Y-.25,np.full(len(X),.1875),21065,count=12)
    np.testing.assert_allclose(normalized_design(C,specs,scales),Z,rtol=1e-12,atol=1e-12)
    if kind=="individual":U=np.eye(Z.shape[1])[:,[0,10,22]]
    else:U=np.linalg.qr(rng.normal(size=(Z.shape[1],3)))[0]
    finish(basis,specs,scales,U)
    expect=Z@U
    np.testing.assert_allclose(basis.extra_matrix(C),expect,atol=1e-12)
    pred=np.column_stack([eval_span(C,r) for r in basis.local_recipes])
    np.testing.assert_allclose(pred,expect,atol=1e-12)
    if kind=="individual":
        assert all(len(rec[1])==1 and len(rec[1][0][2])==1 for rec in basis.local_recipes)


@pytest.mark.parametrize("seed",[21051,21052])
def test_adaptive_local_functions_roundtrip(seed,monkeypatch,tmp_path):
    X,y=make_blobs(n_samples=1500,centers=15,n_features=5,cluster_std=1.2,random_state=seed)
    y=y%3
    a,b=train_test_split(np.arange(len(y)),test_size=.25,random_state=seed,stratify=y)
    monkeypatch.setenv("CERM_MULTICLASS_210","adaptive")
    m=CERMClassifier(random_state=seed).fit(X[a],y[a])
    diag=m.fit_diagnostics_
    assert diag["multiclass_structure"]=="accepted"
    assert diag["extra_shapes"]>0
    p=m.predict_proba(X[b]);q=load_portable(m.export(tmp_path/"m.cerm")).predict_proba(X[b])
    np.testing.assert_allclose(p,q,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(p.sum(1),1.,atol=1e-13)
    assert any(z["kind"] in ("compressed","individual") and z["accepted"] for z in diag["history210"])


def test_multiclass_rare_and_weighted_paths(monkeypatch):
    rng=np.random.default_rng(21066)
    X=rng.normal(size=(350,5));y=rng.integers(0,3,len(X));y[y==2]=1;y[-2:]=2
    monkeypatch.setenv("CERM_MULTICLASS_210","adaptive")
    m=CERMClassifier().fit(X,y)
    assert m.fit_diagnostics_["multiclass_structure"]=="not_applicable"
    w=rng.uniform(.4,1.6,len(X));y=rng.integers(0,3,len(X))
    m=CERMClassifier().fit(X,y,sample_weight=w)
    assert m.fit_diagnostics_["weighted"] and "multiclass_structure" not in m.fit_diagnostics_
    assert m.fit_diagnostics_["converged"]


def test_adaptive_rejection_preserves_dictionary(monkeypatch):
    from cerm._internal.structured import multiclass_basis
    rng=np.random.default_rng(21067);X=rng.normal(size=(400,5));y=rng.integers(0,3,len(X))
    monkeypatch.setenv("CERM_MULTICLASS_210","newton")
    a=CERMClassifier(random_state=21067).fit(X,y)
    monkeypatch.setattr(multiclass_basis,"decision",lambda base,new:(False,0.,1.))
    monkeypatch.setenv("CERM_MULTICLASS_210","adaptive")
    b=CERMClassifier(random_state=21067).fit(X,y)
    assert b.fit_diagnostics_["multiclass_structure"]=="rejected"
    assert b._engine_.basis.grammar.active==a._engine_.basis.grammar.active
    np.testing.assert_array_equal(a.predict_proba(X),b.predict_proba(X))
