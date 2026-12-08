"""Numerical oracles and public contract tests for Stage199 loss extensions."""
import pickle
import numpy as np
import pytest
from scipy.optimize import minimize, LinearConstraint, Bounds
from scipy.special import softmax, expit
from sklearn.base import clone
from sklearn.metrics import mean_pinball_loss
from threadpoolctl import threadpool_limits

from cerm import CERMStructuredRegressor, CERMAdaptiveClassifier
from cerm._internal.structured.losses import (
    HuberLoss, QuantileLoss, TweedieLoss, SoftmaxLoss,
    IndependentLogisticLoss, MultiSquaredLoss,
)
from cerm._internal.structured.generalized_head import fit_head, fit_quantile


@pytest.mark.parametrize("loss", [TweedieLoss(1), TweedieLoss(1.000001), TweedieLoss(1.2), TweedieLoss(1.5), TweedieLoss(1.999999), TweedieLoss(2)])
def test_glm_derivatives(loss):
    rng = np.random.default_rng(19901)
    y = rng.uniform(.1,5,20)
    f = rng.normal(size=len(y))
    h = 1e-5
    r,w = loss.newton_terms(y,f)
    d = (loss.pointwise(y,f+h)-loss.pointwise(y,f-h))/(2*h)
    np.testing.assert_allclose(d,-r,rtol=1e-8,atol=1e-8)
    dw = (loss.newton_terms(y,f-h)[0]-loss.newton_terms(y,f+h)[0])/(2*h)
    np.testing.assert_allclose(dw,w,rtol=1e-8,atol=1e-8)
    assert (w>0).all()


@pytest.mark.parametrize("loss", [HuberLoss(.6), SoftmaxLoss(), IndependentLogisticLoss(), MultiSquaredLoss()])
def test_first_derivative(loss):
    rng = np.random.default_rng(19902)
    n = 15
    if isinstance(loss,HuberLoss):
        f = rng.normal(size=n)
        y = rng.normal(size=n)
    else:
        f = rng.normal(size=(n,3))
        if isinstance(loss,SoftmaxLoss):
            y = np.eye(3)[rng.integers(0,3,n)]
        elif isinstance(loss,IndependentLogisticLoss):
            y = rng.integers(0,2,size=f.shape)
        else:
            y = rng.normal(size=f.shape)
    z = rng.normal(size=f.shape)
    h = 1e-5
    numeric = (loss.value(y,f+h*z)-loss.value(y,f-h*z))/(2*h)
    analytic = -np.sum(loss.negative_gradient(y,f)*z)
    np.testing.assert_allclose(numeric,analytic,atol=2e-8,rtol=1e-8)


@pytest.mark.parametrize("loss", [HuberLoss(.7), TweedieLoss(1), TweedieLoss(1.5), TweedieLoss(2),
                                    SoftmaxLoss(), IndependentLogisticLoss(), MultiSquaredLoss()])
def test_heads_against_independent_bfgs(loss):
    rng = np.random.default_rng(19903)
    A = np.c_[np.ones(100),rng.normal(size=(100,5))]
    f = A@rng.normal(size=(6,3))*.25
    if isinstance(loss,HuberLoss):
        y = f[:,0]+rng.standard_t(3,100)*.3
    elif isinstance(loss,TweedieLoss):
        y = rng.gamma(2,np.exp(f[:,0])/2) if loss.power==2 else rng.poisson(np.exp(f[:,0])).astype(float)
    elif isinstance(loss,SoftmaxLoss):
        pr = softmax(f,axis=1)
        y = np.eye(3)[np.array([rng.choice(3,p=p) for p in pr])]
    elif isinstance(loss,IndependentLogisticLoss):
        y = rng.binomial(1,expit(f)).astype(float)
    else:
        y = f+rng.normal(size=f.shape)*.5
    pen = np.full(6,.5)
    pen[0] = 1e-6
    with threadpool_limits(limits=1):
        b,diag = fit_head(loss,A,y,pen)
        assert diag["converged"]
        pp = pen if y.ndim==1 else pen[:,None]
        def fun(flat):
            B = flat.reshape(b.shape)
            z = A@B
            if isinstance(loss,TweedieLoss):
                r,_ = loss.newton_terms(y,z)
            else:
                r = loss.negative_gradient(y,z)
            return loss.value(y,z)+.5*np.sum(pp*B*B), (-A.T@r+pp*B).ravel()
        ref = minimize(fun,np.zeros(b.size),jac=True,method="BFGS",options={"gtol":1e-8})
        val,g = fun(b.ravel())
        np.testing.assert_allclose(val,ref.fun,rtol=1e-9,atol=1e-8)
        assert np.max(abs(g))<1e-4


@pytest.mark.parametrize("tau", [.1,.5,.9])
def test_quantile_against_explicit_slack_qp(tau):
    rng = np.random.default_rng(19904)
    n,p = 28,4
    A = np.c_[np.ones(n),rng.normal(size=(n,p-1))]
    y = A@rng.normal(size=p)+rng.normal(size=n)
    pen = np.array([.02,.5,.5,.5])
    b,diag = fit_quantile(A,y,pen,tau)
    assert diag["converged"]
    # Independent constrained formulation with e+ and e- variables.
    def objective(v):
        return .5*np.sum(pen*v[:p]**2)+tau*np.sum(v[p:p+n])+(1-tau)*np.sum(v[p+n:])
    def jac(v):
        return np.r_[pen*v[:p],np.full(n,tau),np.full(n,1-tau)]
    constraint = LinearConstraint(np.c_[A,np.eye(n),-np.eye(n)],y,y)
    e = y-A@b
    init = np.r_[b,np.maximum(e,0),np.maximum(-e,0)]
    bounds = Bounds(np.r_[np.full(p,-np.inf),np.zeros(2*n)],np.full(p+2*n,np.inf))
    ref = minimize(objective,init,jac=jac,method="SLSQP",constraints=[constraint],bounds=bounds,
                   options={"ftol":1e-11,"maxiter":1000})
    assert ref.success
    np.testing.assert_allclose(diag["objective"],ref.fun,atol=5e-5,rtol=1e-6)


def sample():
    rng = np.random.default_rng(19905)
    X = rng.uniform(-1,1,(220,5))
    f = 1.1*X[:,0]-.8*X[:,1]+X[:,2]*X[:,3]
    return rng,X,f


@pytest.mark.parametrize("name", ["huber","quantile","multi_quantile","poisson","gamma","tweedie","squared"])
def test_public_regression_extensions(name):
    rng,X,f = sample()
    y = f+rng.normal(size=len(f))*.2
    kw = {}
    if name=="poisson":
        y = rng.poisson(np.exp(f))
    elif name=="gamma":
        y = np.exp(f)
    elif name=="tweedie":
        y = rng.gamma(2,np.exp(f)/2)*(rng.random(len(f))>.2)
    elif name=="multi_quantile":
        kw["quantiles"] = (.9,.1,.5)
    elif name=="squared":
        y = np.c_[y,2*f+X[:,4]]
    m = CERMStructuredRegressor(loss=name,random_state=19905,**kw)
    assert clone(m).get_params()==m.get_params()
    m.fit(X,y)
    assert m.fit_diagnostics_["engine"]=="structured_shared_reference"
    p = m.predict(X[:10])
    assert np.isfinite(p).all()
    if name=="multi_quantile":
        assert p.shape==(10,3)
        assert (np.diff(p,axis=1)>=0).all()
        np.testing.assert_array_equal(m._quantiles_,[.1,.5,.9])
        expected = -np.mean([mean_pinball_loss(y[:10],p[:,j],alpha=t) for j,t in enumerate(m._quantiles_)])
        np.testing.assert_allclose(m.score(X[:10],y[:10]),expected)
    elif name=="squared":
        assert p.shape==(10,2)
    else:
        assert p.shape==(10,)
    if name in ("poisson","gamma","tweedie"):
        assert (p>0).all()
    np.testing.assert_array_equal(p,pickle.loads(pickle.dumps(m)).predict(X[:10]))
    np.testing.assert_allclose(p[:1],m.predict(X[:1]),atol=1e-12,rtol=1e-12)
    assert m._engine_.beta.shape[0]==m.fit_diagnostics_["basis_width"]


@pytest.mark.parametrize("task", ["multiclass","multilabel","constant_multilabel"])
def test_public_classification_extensions(task):
    rng,X,f = sample()
    if task=="multiclass":
        y = np.array(["first","second","third"])[np.digitize(f,[-.4,.4])]
    elif task=="multilabel":
        y = np.c_[f>0,X[:,4]>.1,np.zeros(len(X)),np.ones(len(X))].astype(int)
    else:
        y = np.c_[np.zeros(len(X)),np.ones(len(X))].astype(int)
    m = CERMAdaptiveClassifier(random_state=19905).fit(X,y)
    p = m.predict_proba(X[:12]);pred = m.predict(X[:12]);f0 = m.decision_function(X[:12])
    assert np.isfinite(p).all() and np.isfinite(f0).all()
    assert p.shape==f0.shape
    assert m.fit_diagnostics_["strategy"]=="shared_basis"
    if task=="multiclass":
        np.testing.assert_allclose(p.sum(axis=1),1.)
        np.testing.assert_allclose(softmax(f0,axis=1),p,atol=1e-12)
        np.testing.assert_array_equal(pred,m.classes_[p.argmax(1)])
    else:
        assert p.shape==(12,y.shape[1])
        np.testing.assert_array_equal(pred,(p>=.5).astype(int))
        np.testing.assert_array_equal(pred[:,-2:],y[:12,-2:])
    np.testing.assert_array_equal(p,pickle.loads(pickle.dumps(m)).predict_proba(X[:12]))
    assert m._engine_.beta.shape==(m.fit_diagnostics_["basis_width"],p.shape[1])


def test_loss_domain_and_parameter_rejections():
    _,X,f = sample()
    bad = [("unknown",{},f),("huber",{"huber_delta":0},f),
           ("quantile",{"quantile":1},f),("multi_quantile",{"quantiles":(.5,.5)},f),
           ("multi_quantile",{"non_crossing":"bad"},f),("poisson",{},-np.ones(len(f))),
           ("gamma",{},np.zeros(len(f))),("tweedie",{"tweedie_power":3},np.ones(len(f))),
           ("huber",{},np.c_[f,f])]
    for loss,kw,y in bad:
        with pytest.raises(ValueError):
            CERMStructuredRegressor(loss=loss,**kw).fit(X,y)
    with pytest.raises(ValueError):
        CERMAdaptiveClassifier().fit(X,np.c_[np.zeros(len(f)),np.full(len(f),2)])


def test_all_zero_loglink_and_refit():
    _,X,f = sample()
    m = CERMStructuredRegressor(loss="poisson").fit(X,np.zeros(len(X)))
    assert np.all((m.predict(X)>0)&(m.predict(X)<1e-3))
    m.set_params(loss="squared").fit(X,f)
    assert m.fit_diagnostics_["engine"]=="structured_stage182"
    c = CERMAdaptiveClassifier().fit(X,np.c_[f>0,X[:,4]>.1])
    assert c.predict(X).shape==(len(X),2)
    c.fit(X,f>0)
    assert c.predict(X).shape==(len(X),)


def test_quantile_uncorrected_and_glm_near_endpoints():
    rng,X,f = sample()
    y = f+rng.normal(size=len(f))*.4
    m = CERMStructuredRegressor(loss="multi_quantile",quantiles=(.2,.8),
                                non_crossing="none").fit(X,y)
    np.testing.assert_allclose(m.predict(X),m._engine_.raw(X))
    for power in (1.000001,1.999999):
        y = rng.gamma(2,np.exp(f)/2)
        m = CERMStructuredRegressor(loss="tweedie",tweedie_power=power).fit(X,y)
        assert np.isfinite(m.predict(X)).all()
        assert m.fit_diagnostics_["converged"]
