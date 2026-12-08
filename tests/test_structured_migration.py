"""Weighted loss oracles and input-adaptation migration contracts."""
import pickle
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize, LinearConstraint, Bounds
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits
from cerm import CERMStructuredRegressor as R, CERMAdaptiveClassifier as C
from cerm._internal.structured.losses import (
    SQUARED, LOGISTIC, MultiSquaredLoss, HuberLoss, QuantileLoss,
    TweedieLoss, SoftmaxLoss, IndependentLogisticLoss,
)
from cerm._internal.structured.generalized_head import fit_head, fit_quantile
from cerm._internal.structured.weights import WeightedLoss


def data():
    rng=np.random.default_rng(20001)
    X=rng.normal(size=(160,4))
    f=X[:,0]-.4*X[:,1]+.3*X[:,2]*X[:,3]
    return rng,X,f


@pytest.mark.parametrize("loss", [SQUARED,LOGISTIC,MultiSquaredLoss(),HuberLoss(.7),
                                  TweedieLoss(1),TweedieLoss(1.5),TweedieLoss(2),
                                  SoftmaxLoss(),IndependentLogisticLoss()])
def test_weighted_heads_against_explicit_objective(loss):
    rng=np.random.default_rng(20002)
    A=np.c_[np.ones(90),rng.normal(size=(90,5))]
    f=A@rng.normal(size=(6,3))*.3
    w=rng.uniform(.1,2,len(A))
    pen=np.full(A.shape[1],.5);pen[0]=1e-6
    if loss is LOGISTIC:y=rng.binomial(1,expit(f[:,0])).astype(float)
    elif isinstance(loss,TweedieLoss):
        y=rng.gamma(2,np.exp(f[:,0])/2) if loss.power==2 else rng.poisson(np.exp(f[:,0])).astype(float)
    elif isinstance(loss,SoftmaxLoss):
        y=np.eye(3)[[rng.choice(3,p=p) for p in softmax(f,axis=1)]]
    elif isinstance(loss,IndependentLogisticLoss):y=rng.binomial(1,expit(f)).astype(float)
    elif isinstance(loss,MultiSquaredLoss):y=f+rng.normal(size=f.shape)*.5
    else:y=f[:,0]+rng.normal(size=len(f))*.5
    with threadpool_limits(limits=1):
        b,diag=fit_head(loss,A,y,pen,w)
        assert diag["converged"]
        pp=pen if y.ndim==1 else pen[:,None]
        ww=w if y.ndim==1 else w[:,None]
        def fun(x):
            B=x.reshape(b.shape);z=A@B
            r=loss.negative_gradient(y,z) if hasattr(loss,"negative_gradient") else loss.newton_terms(y,z)[0]
            return float(w@loss.pointwise(y,z)+.5*np.sum(pp*B*B)),(-A.T@(ww*r)+pp*B).ravel()
        ref=minimize(fun,np.zeros(b.size),jac=True,method="BFGS",options={"gtol":1e-8})
        val,g=fun(b.ravel())
        np.testing.assert_allclose(val,ref.fun,rtol=1e-9,atol=1e-8)
        assert np.max(abs(g))<1e-4
        np.testing.assert_allclose(WeightedLoss(loss,w).value(y,A@b), w@loss.pointwise(y,A@b),rtol=1e-12)


@pytest.mark.parametrize("tau",[.1,.5,.9])
def test_weighted_pinball_against_slack_qp(tau):
    rng=np.random.default_rng(20003);n,p=28,4
    A=np.c_[np.ones(n),rng.normal(size=(n,p-1))]
    y=A@rng.normal(size=p)+rng.normal(size=n)
    w=rng.uniform(.2,2,n);pen=np.array([.02,.5,.5,.5])
    b,d=fit_quantile(A,y,pen,tau,sample_weight=w)
    assert d["converged"]
    def obj(v):return .5*np.sum(pen*v[:p]**2)+tau*(w@v[p:p+n])+(1-tau)*(w@v[p+n:])
    def jac(v):return np.r_[pen*v[:p],tau*w,(1-tau)*w]
    e=y-A@b
    ref=minimize(obj,np.r_[b,np.maximum(e,0),np.maximum(-e,0)],jac=jac,method="SLSQP",
                 constraints=[LinearConstraint(np.c_[A,np.eye(n),-np.eye(n)],y,y)],
                 bounds=Bounds(np.r_[np.full(p,-np.inf),np.zeros(2*n)],np.full(p+2*n,np.inf)),
                 options={"ftol":1e-11,"maxiter":1000})
    assert ref.success
    np.testing.assert_allclose(d["objective"],ref.fun,atol=8e-5,rtol=1e-6)
    np.testing.assert_allclose(d["objective"],w@QuantileLoss(tau).pointwise(y,A@b)+.5*(pen*b)@b)


@pytest.mark.parametrize("kind",["reg","binary","softmax","multilabel","multioutput","poisson","huber","quantile","multi_quantile","gamma","tweedie"])
def test_weighted_public_route_and_zero_rows(kind):
    rng,X,f=data()
    y=f.copy()
    if kind in ("binary","softmax","multilabel"):
        def maker():return C(random_state=20001)
        y=(f>0) if kind=="binary" else np.digitize(f,[-.4,.4]) if kind=="softmax" else np.c_[f>0,X[:,2]>0]
    elif kind=="multioutput":
        def maker():return R(random_state=20001)
        y=np.c_[f,f*f]
    else:
        loss="squared" if kind=="reg" else kind
        def maker():return R(loss=loss,random_state=20001)
        if kind in ("poisson","gamma","tweedie"):y=np.exp(f)
    w=rng.uniform(.1,2,len(X));w[:10]=0
    keep=w>0
    m=maker().fit(X,y,sample_weight=w)
    ref=maker().fit(X[keep],y[keep],sample_weight=w[keep])
    assert m.fit_diagnostics_["weighted"]
    def pred(m):return m.predict_proba(X[:20]) if isinstance(m,C) else m.predict(X[:20])
    np.testing.assert_array_equal(pred(m),pred(ref))
    np.testing.assert_array_equal(pred(m),pred(pickle.loads(pickle.dumps(m))))
    assert np.isfinite(pred(m)).all()


@pytest.mark.parametrize("model,target",[(R(),lambda f:f),(C(),lambda f:f>0)])
def test_unit_weights_preserve_optimized_path(model,target):
    from sklearn.base import clone
    _,X,f=data()
    a=clone(model).fit(X,target(f))
    b=clone(model).fit(X,target(f),sample_weight=np.ones(len(X)))
    np.testing.assert_array_equal(a.predict(X),b.predict(X))
    np.testing.assert_array_equal(a._engine_.predict(X),b._engine_.predict(X))
    assert a.fit_diagnostics_["engine"]==b.fit_diagnostics_["engine"]
    for w in (-1.,np.zeros(len(X)),np.ones(len(X)-1),np.full(len(X),np.nan)):
        with pytest.raises(ValueError,match="sample_weight"):
            clone(model).fit(X,target(f),sample_weight=w)


@pytest.mark.parametrize("kind",["reg","binary","softmax","multilabel"])
def test_typed_input_fit_predict(kind):
    rng,X,f=data()
    df=pd.DataFrame({"x":X[:,0],"category":rng.choice(["a","b","c",None],len(X)),
                     "nullable":pd.array(rng.integers(0,4,len(X)),dtype="Int64")})
    df.loc[:7,"x"]=np.nan;df.loc[:4,"nullable"]=pd.NA
    v=df.iloc[:12].copy()
    v.loc[0,"category"]="previously unseen";v.loc[1,"x"]=np.nan
    w=rng.uniform(.1,2,len(X));w[:2]=0
    if kind=="reg":m=R();y=f
    else:
        m=C()
        y=(f>0) if kind=="binary" else np.digitize(f,[-.4,.4]) if kind=="softmax" else np.c_[f>0,X[:,1]>0]
    m.fit(df,y,sample_weight=w)
    assert m.n_features_in_==3
    assert m.fit_diagnostics_["adapted_features"]==9
    p=m.predict(v)
    np.testing.assert_array_equal(p,pickle.loads(pickle.dumps(m)).predict(v))
    assert np.isfinite(p).all()
    with pytest.raises(ValueError):m.predict(v[["category","x","nullable"]])
    # Categories observed only at zero weight do not become fitted levels.
    df.loc[:1,"category"]="zero-only"
    m.fit(df,y,sample_weight=w)
    assert "zero-only" not in m._input_adapter_.specs[1][1]


def test_inference_missing_after_finite_fit_and_category_budget():
    _,X,f=data()
    m=R().fit(X,f)
    v=X[:5].copy();v[0,0]=np.nan
    z=v.copy();z[0,0]=np.median(X[:,0])
    np.testing.assert_array_equal(m.predict(v),m.predict(z))
    wide = R().fit(pd.DataFrame({str(j):[str(i) for i in range(len(X))] for j in range(5)}),f)
    assert wide.fit_diagnostics_["adapted_features"] == 90
    assert wide.fit_diagnostics_["active_features"] <= 64
    df=pd.DataFrame(np.ones((len(X),2)),columns=["x","x"])
    with pytest.raises(ValueError,match="Duplicate"):
        C().fit(df,f>0)

def test_primary_default_names_and_removed_legacy_imports():
    import cerm
    import importlib.util
    import subprocess
    import sys
    from sklearn.base import clone
    from cerm import CERMRegressor, CERMClassifier
    assert issubclass(CERMRegressor,R) and issubclass(CERMClassifier,C)
    for name in ("CERMFusedRegressor","CERMGeneralizedRegressor","CERMRidgeRegressor",
                 "CERMMultiOutputRegressor","CERMMultiLabelClassifier","CERMAdaptiveRegressor",
                 "CERMSearchCV","CERMConfig","verify_export"):
        assert name not in dir(cerm)
        with pytest.raises(AttributeError):
            getattr(cerm,name)
    for name in ("legacy","estimator","fused_regression","adaptive_regression",
                 "generalized_regression","_compat","_internal.perturbation",
                 "_internal.cerm_training_core_runtime"):
        assert importlib.util.find_spec("cerm."+name) is None
    assert set(cerm.__all__)=={"__version__","show_versions","CERMRegressor","CERMClassifier","CERMStructuredRegressor","CERMAdaptiveClassifier","load_portable"}
    subprocess.run([sys.executable,"-c",
        "import sys,cerm; assert 'cerm.structured' not in sys.modules; assert 'sklearn' not in sys.modules"],check=True)
    _,X,f=data()
    for m,y in [(CERMRegressor(),f),(CERMRegressor(loss="poisson"),np.exp(f)),
                (CERMClassifier(),f>0),(CERMClassifier(),np.digitize(f,[-.4,.4])),
                (CERMClassifier(),np.c_[f>0,X[:,1]>0])]:
        m=clone(m).fit(X,y)
        assert m.fit_diagnostics_["engine"].startswith("structured")
        np.testing.assert_array_equal(m.predict(X[:5]),pickle.loads(pickle.dumps(m)).predict(X[:5]))
